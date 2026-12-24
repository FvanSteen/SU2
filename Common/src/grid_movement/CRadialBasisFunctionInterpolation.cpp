/*!
 * \file CRadialBasisFunctionInterpolation.cpp
 * \brief Subroutines for moving mesh volume elements using Radial Basis Function interpolation.
 * \author F. van Steen
 * \version 8.6.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 *
 * SU2 is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * SU2 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with SU2. If not, see <http://www.gnu.org/licenses/>.
 */

#include "../../include/grid_movement/CRadialBasisFunctionInterpolation.hpp"
#include "../../include/interface_interpolation/CRadialBasisFunction.hpp"
#include "../../include/toolboxes/geometry_toolbox.hpp"
#include "../../include/adt/CADTPointsOnlyClass.hpp"
#include "../../include/toolboxes/CSymmetricMatrix.hpp"

CRadialBasisFunctionInterpolation::CRadialBasisFunctionInterpolation(CGeometry* geometry, CConfig* config)
    : CVolumetricMovement(geometry) {}

CRadialBasisFunctionInterpolation::~CRadialBasisFunctionInterpolation() { ClearNodes(); }

void CRadialBasisFunctionInterpolation::SetVolume_Deformation(CGeometry* geometry, CConfig* config, bool UpdateGeo,
                                                              bool Derivative, bool ForwardProjectionDerivative) {
  /*--- Retrieve type of RBF and its support radius ---*/

  const auto kindRBF = config->GetKindRadialBasisFunction();
  const su2double radius = config->GetRadialBasisFunctionParameter();

  su2double MinVolume, MaxVolume;

  /*--- Retrieving number of deformation steps and screen output from config ---*/

  const auto Nonlinear_Iter = config->GetGridDef_Nonlinear_Iter();
  auto Screen_Output = config->GetDeform_Output();

  /*--- Disable the screen output if we're running SU2_CFD ---*/

  if (config->GetKind_SU2() == SU2_COMPONENT::SU2_CFD && !Derivative) Screen_Output = false;
  if (config->GetSmoothGradient()) Screen_Output = true;

  /*--- Removing the nodes of a previous deformation, e.g. in case of a deforming mesh in SU2_CFD ---*/
  ClearNodes();

  /*--- Determining the boundary and internal nodes. Setting the control nodes. ---*/
  SetBoundNodes(geometry, config);

  vector<unsigned long> internalNodes;
  SetInternalNodes(geometry, config, internalNodes);

  SetCtrlNodes(config);

  /*--- Looping over the number of deformation iterations ---*/
  for (auto iNonlinear_Iter = 0ul; iNonlinear_Iter < Nonlinear_Iter; iNonlinear_Iter++) {
    /*--- Compute min volume in the entire mesh. ---*/

    const std::string areaOrVol = nDim == 2 ? "area: " : "volume: ";

    ComputeDeforming_Element_Volume(geometry, MinVolume, MaxVolume, Screen_Output);
    if (rank == MASTER_NODE && Screen_Output)
      cout << "Min. " << areaOrVol << MinVolume << ", max. " << areaOrVol << MaxVolume << ".\n";

    /*--- Solving the RBF system, resulting in the interpolation coefficients ---*/
    SolveRBFSystem(geometry, config, kindRBF, radius, Screen_Output);

    /*--- Updating the coordinates of the grid ---*/
    if (rank == MASTER_NODE && Screen_Output) cout << "Updating grid coordinates\n";
    UpdateGridCoord(geometry, config, kindRBF, radius, internalNodes);

    if (UpdateGeo) {
      UpdateDualGrid(geometry, config);
    }

    /*--- Check for failed deformation (negative volumes). ---*/

    ComputeDeforming_Element_Volume(geometry, MinVolume, MaxVolume, Screen_Output);

    /*--- Calculate amount of nonconvex elements ---*/

    ComputenNonconvexElements(geometry, Screen_Output);

    if (rank == MASTER_NODE && Screen_Output) {
      cout << "Non-linear iter: " << iNonlinear_Iter + 1 << "/" << Nonlinear_Iter << ". ";
      cout << "Min. " << areaOrVol << MinVolume << ".\n";
    }
  }
}

void CRadialBasisFunctionInterpolation::SolveRBFSystem(CGeometry* geometry, CConfig* config, const RADIAL_BASIS& type,
                                                       const su2double radius, bool Screen_Output) {
  /*--- In case of data reduction an iterative greedy algorithm is applied
          to perform the interpolation with a reduced set of control nodes.
          Otherwise with a full set of control nodes. ---*/
  const auto& rbfParam = config->GetRBFParam();

  if (rbfParam.DataReduction) {
    /*--- Local maximum error node and corresponding maximum error  ---*/
    unsigned long maxErrorNodeLocal;
    su2double maxErrorLocal{0};

    /*--- Obtaining the initial maximum error nodes, which are found based on the maximum applied deformation. */
    if (ctrl_node_indices.empty()) {
      GetInitMaxErrorNode(geometry, config, maxErrorNodeLocal, maxErrorLocal);
      SU2_MPI::Allreduce(&maxErrorLocal, &MaxErrorGlobal, 1, MPI_DOUBLE, MPI_MAX, SU2_MPI::GetComm());
      DataReductionTolerance = rbfParam.GreedyTolerance * MaxErrorGlobal;
    }

    /*--- Number of greedy iterations. ---*/
    unsigned short greedyIter = 0;

    if (rank == MASTER_NODE) {
      cout << "Greedy iteration, Global nr. of ctrl nodes, Max error.\n";
    }

    /*--- While the maximum error is above the tolerance, data reduction algorithm is continued. ---*/
    while (MaxErrorGlobal > DataReductionTolerance || greedyIter == 0) {
      /*--- In case of a nonzero local error, control nodes are added ---*/
      if (maxErrorLocal > 0) {
        AddControlNode(maxErrorNodeLocal);
      }

      /*--- Obtaining the global number of control nodes. ---*/
      ComputeNCtrlNodesGlobal();

      /*--- Obtaining the interpolation coefficients. ---*/
      GetInterpCoeffs(geometry, config, type, radius);

      /*--- Determining the interpolation error, of the non-control boundary nodes. ---*/
      GetInterpError(geometry, config, type, radius, maxErrorNodeLocal, maxErrorLocal);
      SU2_MPI::Allreduce(&maxErrorLocal, &MaxErrorGlobal, 1, MPI_DOUBLE, MPI_MAX, SU2_MPI::GetComm());

      if (rank == MASTER_NODE && Screen_Output) {
        cout << "  " << greedyIter << "  " << nCtrlNodesGlobal << "  " << MaxErrorGlobal << "\n";
      }
      greedyIter++;
    }
  } else {
    /*--- Obtaining the interpolation coefficients. ---*/
    GetInterpCoeffs(geometry, config, type, radius);
  }
}

void CRadialBasisFunctionInterpolation::GetInterpCoeffs(CGeometry* geometry, CConfig* config, const RADIAL_BASIS& type,
                                                        const su2double radius) {
  /*--- Obtaining the control nodes coordinates and distributing over all processes. ---*/
  SetCtrlNodeCoords(geometry);

  /*--- Obtaining the deformation of the control nodes. ---*/
  SetDeformation(geometry, config);

  /*--- Computation of the (inverse) interpolation matrix. ---*/
  su2passivematrix invInterpMat;
  ComputeInterpolationMatrix(geometry, type, radius, invInterpMat);

  /*--- Obtaining the interpolation coefficients. ---*/
  ComputeInterpCoeffs(invInterpMat);
}

void CRadialBasisFunctionInterpolation::SetBoundNodes(CGeometry* geometry, CConfig* config) {
  /*--- Each node is added only once. Nodes shared by multiple markers are assigned to a deformation marker
    if possible, such that their prescribed displacement is used. Therefore the deformation markers are
    considered first. ---*/
  vector<bool> isAdded(geometry->GetnPoint(), false);

  for (const bool deformationMarkers : {true, false}) {
    for (auto iMarker = 0u; iMarker < config->GetnMarker_All(); iMarker++) {
      /*--- Skipping markers considered as internal and send/receive markers ---*/
      if (config->GetMarker_All_Deform_Mesh_Internal(iMarker) || config->GetMarker_All_SendRecv(iMarker)) continue;
      if (IsDeformationMarker(config, iMarker) != deformationMarkers) continue;

      for (auto iVertex = 0ul; iVertex < geometry->nVertex[iMarker]; iVertex++) {
        const auto iNode = geometry->vertex[iMarker][iVertex]->GetNode();

        /*--- Only nodes owned by this rank, halo nodes are obtained from the owning rank ---*/
        if (geometry->nodes->GetDomain(iNode) && !isAdded[iNode]) {
          isAdded[iNode] = true;
          const auto type = config->GetMarker_All_Deform_Mesh_Slide(iMarker) ? GetSlidingNodeType(geometry, config, iNode)
                                                                             : NODETYPE::DISPLACED;
          nodes.push_back(new CRadialBasisFunctionNode(iNode, iMarker, iVertex, type));
        }
      }
    }
  }

  /*--- Indices of the nodes per type and per global marker ---*/
  for (auto iNode = 0ul; iNode < nodes.size(); iNode++) {
    const auto iMarker = nodes[iNode]->GetMarker();
    const auto globalMarker = config->GetMarker_CfgFile_TagBound(config->GetMarker_All_TagBound(iMarker));
    node_indices[nodes[iNode]->GetNodeType()][globalMarker].push_back(iNode);
  }
}

CRadialBasisFunctionNode::NODETYPE CRadialBasisFunctionInterpolation::GetSlidingNodeType(CGeometry* geometry,
                                                                                         CConfig* config,
                                                                                         unsigned long iPoint) const {
  /*--- The type of a node on a sliding marker follows from the number of (non send/receive) markers it lies on.
    On a single marker it slides along the boundary, on two markers in 3D it slides along their intersection.
    Corner nodes, on more markers, are fixed. ---*/
  unsigned short nMarkers = 0;
  for (auto iMarker = 0u; iMarker < config->GetnMarker_All(); iMarker++) {
    if (!config->GetMarker_All_SendRecv(iMarker) && geometry->nodes->GetVertex(iPoint, iMarker) != -1) nMarkers++;
  }

  if (nMarkers == 1) return (nDim == 2) ? NODETYPE::EDGE : NODETYPE::SURFACE;
  if (nDim == 3 && nMarkers == 2) return NODETYPE::EDGE;
  return NODETYPE::DISPLACED;
}

void CRadialBasisFunctionInterpolation::SetCtrlNodes(CConfig* config) {
  /*--- Assigning the control nodes. In case of data reduction starting with an empty set. ---*/

  if (!config->GetRBFParam().DataReduction) {
    ctrl_node_indices.resize(nodes.size());
    for (auto iNode = 0ul; iNode < nodes.size(); iNode++) {
      nodes[iNode]->SetControl();
      ctrl_node_indices[iNode] = iNode;
    }
  }

  /*--- Obtaining the total number of control nodes. ---*/
  ComputeNCtrlNodesGlobal();
}

void CRadialBasisFunctionInterpolation::ComputeInterpolationMatrix(CGeometry* geometry, const RADIAL_BASIS& type,
                                                                   const su2double radius,
                                                                   su2passivematrix& invInterpMat) {
  /*--- In case of parallel computation, the interpolation coefficients are computed on the master node ---*/

  if (rank == MASTER_NODE) {
    CSymmetricMatrix interpMat;

    /*--- Initialization of the interpolation matrix ---*/
    interpMat.Initialize(nCtrlNodesGlobal);

    /*--- Construction of the interpolation matrix.
      Since this matrix is symmetric only upper halve has to be considered ---*/

    /*--- Looping over the target nodes ---*/
    for (auto iNode = 0ul; iNode < nCtrlNodesGlobal; iNode++) {
      /*--- Looping over the control nodes ---*/
      for (auto jNode = iNode; jNode < nCtrlNodesGlobal; jNode++) {
        /*--- Distance between nodes ---*/
        auto dist = GeometryToolbox::Distance(nDim, CtrlCoords[iNode], CtrlCoords[jNode]);

        /*--- Evaluation of RBF ---*/
        interpMat(iNode, jNode) = SU2_TYPE::GetValue(CRadialBasisFunction::Get_RadialBasisValue(type, radius, dist));
      }
    }

    /*--- Obtaining lower halve using symmetry ---*/
    const bool kernelIsSPD = (type == RADIAL_BASIS::WENDLAND_C2) || (type == RADIAL_BASIS::GAUSSIAN) ||
                             (type == RADIAL_BASIS::INV_MULTI_QUADRIC);

    /*--- inverting the interpolation matrix ---*/
    interpMat.Invert(kernelIsSPD);
    invInterpMat = interpMat.StealData();
  }
}

void CRadialBasisFunctionInterpolation::SetDeformation(CGeometry* geometry, CConfig* config) {
  /*--- Initialization of the deformation vector ---*/
  su2activematrix localDeformation(ctrl_node_indices.size(), nDim);

  /*--- If requested (no by default) impose the surface deflections in
    increments and solve the grid deformation with
    successive small deformations. ---*/
  const su2double VarIncrement = 1.0 / config->GetGridDef_Nonlinear_Iter();

  /*--- Loop over the control nodes ---*/
  for (auto iNode = 0ul; iNode < ctrl_node_indices.size(); iNode++) {
    const auto* node = nodes[ctrl_node_indices[iNode]];
    const auto iMarker = node->GetMarker();

    /*--- Setting nonzero displacement of the deformation markers, else setting zero displacement for static markers
     * ---*/
    if (IsDeformationMarker(config, iMarker)) {
      for (auto iDim = 0u; iDim < nDim; iDim++) {
        localDeformation(iNode, iDim) =
            SU2_TYPE::GetValue(geometry->vertex[iMarker][node->GetVertex()]->GetVarCoord()[iDim] * VarIncrement);
      }
    } else {
      for (auto iDim = 0u; iDim < nDim; iDim++) {
        localDeformation(iNode, iDim) = 0.0;
      }
    }
  }

  /*--- In case of a parallel computation, the deformation of all control nodes is send to the master process ---*/
#ifdef HAVE_MPI

  /*--- Local size ---*/
  unsigned long localSize = localDeformation.size();

  /*--- Array containing the local number of control nodes ---*/
  std::vector<unsigned long> localSizesArr(size);

  /*--- gathering local control node coordinate sizes on all processes. ---*/
  SU2_MPI::Allgather(&localSize, 1, MPI_UNSIGNED_LONG, localSizesArr.data(), 1, MPI_UNSIGNED_LONG, SU2_MPI::GetComm());

  /*--- Gathering all deformation vectors on the master node ---*/
  if (rank == MASTER_NODE) {
    /*--- resizing the global deformation vector. ---*/
    CtrlNodeDeformation.resize(nCtrlNodesGlobal, nDim);

    /*--- Receiving the local deformation vector from other processes ---*/
    unsigned long start_idx = 0;
    for (auto iProc = 0; iProc < size; iProc++) {
      if (iProc != MASTER_NODE) {
        SU2_MPI::Recv(CtrlNodeDeformation.data() + start_idx, localSizesArr[iProc], MPI_DOUBLE, iProc, 0,
                      SU2_MPI::GetComm(), MPI_STATUS_IGNORE);
      } else {
        for (auto i = 0ul; i < localDeformation.size(); ++i) {
          CtrlNodeDeformation.data()[start_idx + i] = localDeformation.data()[i];
        }
      }
      start_idx += localSizesArr[iProc];
    }
  } else {
    /*--- Sending the local deformation vector to the master node ---*/
    SU2_MPI::Send(localDeformation.data(), localDeformation.size(), MPI_DOUBLE, MASTER_NODE, 0, SU2_MPI::GetComm());
    CtrlNodeDeformation = std::move(localDeformation);
  }
#else
  CtrlNodeDeformation = std::move(localDeformation);
#endif
}

void CRadialBasisFunctionInterpolation::SetInternalNodes(CGeometry* geometry, CConfig* config,
                                                         vector<unsigned long>& internalNodes) {
  /*--- Flag the boundary nodes with known deformation ---*/
  vector<bool> isBoundNode(geometry->GetnPoint(), false);
  for (const auto* node : nodes) {
    isBoundNode[node->GetIndex()] = true;
  }

  /*--- All other nodes owned by this rank are internal nodes. This includes nodes on markers
    considered as internal and nodes on the partition interface. Halo nodes are excluded, their
    coordinates are obtained from the owning rank after the update. ---*/
  for (auto iPoint = 0ul; iPoint < geometry->GetnPoint(); iPoint++) {
    if (geometry->nodes->GetDomain(iPoint) && !isBoundNode[iPoint]) {
      internalNodes.push_back(iPoint);
    }
  }
}

void CRadialBasisFunctionInterpolation::ComputeInterpCoeffs(su2passivematrix& invInterpMat) {
  /*--- resizing the interpolation coefficient vector ---*/
  InterpCoeff.resize(nCtrlNodesGlobal, nDim) = su2double(0.0);

  /*--- Coefficients are found on the master process. Resulting coefficient is found by summing the
    multiplications of inverse interpolation matrix entries with deformation ---*/
  if (rank == MASTER_NODE) {
    for (auto iNode = 0ul; iNode < nCtrlNodesGlobal; iNode++) {
      for (auto jNode = 0ul; jNode < nCtrlNodesGlobal; jNode++) {
        for (auto iDim = 0u; iDim < nDim; iDim++) {
          InterpCoeff(iNode, iDim) += invInterpMat(iNode, jNode) * CtrlNodeDeformation(jNode, iDim);
        }
      }
    }
  }

/*--- Broadcasting the interpolation coefficients ---*/
#ifdef HAVE_MPI
  SU2_MPI::Bcast(InterpCoeff.data(), InterpCoeff.size(), MPI_DOUBLE, MASTER_NODE, SU2_MPI::GetComm());
#endif
}

void CRadialBasisFunctionInterpolation::UpdateGridCoord(CGeometry* geometry, CConfig* config, const RADIAL_BASIS& type,
                                                        const su2double radius,
                                                        const vector<unsigned long>& internalNodes) {
  /*--- Update of internal node coordinates ---*/
  UpdateInternalCoords(geometry, type, radius, internalNodes);

  /*--- Update of boundary node coordinates ---*/
  UpdateBoundCoords(geometry, config, type, radius);

  if (config->GetRBFParam().DataReduction) {
    SetCorrection(geometry, config, type, internalNodes);
  }
  /*--- Halo nodes are not updated above, their coordinates are obtained from the owning rank.
    This also keeps the coordinates of periodic halo nodes consistent. ---*/
  geometry->InitiateComms(geometry, config, MPI_QUANTITIES::COORDINATES);
  geometry->CompleteComms(geometry, config, MPI_QUANTITIES::COORDINATES);
}

void CRadialBasisFunctionInterpolation::UpdateInternalCoords(CGeometry* geometry, const RADIAL_BASIS& type,
                                                             const su2double radius,
                                                             const vector<unsigned long>& internalNodes) {
  /*--- Loop over the internal nodes ---*/
  for (auto iNode = 0ul; iNode < internalNodes.size(); iNode++) {
    su2double var_coord[3] = {0.0};

    /*--- Loop for contribution of each control node ---*/
    for (auto jNode = 0ul; jNode < nCtrlNodesGlobal; jNode++) {
      /*--- Determine distance between considered internal and control node ---*/
      auto dist = GeometryToolbox::Distance(nDim, CtrlCoords[jNode], geometry->nodes->GetCoord(internalNodes[iNode]));

      /*--- Evaluate RBF based on distance ---*/
      auto rbf = SU2_TYPE::GetValue(CRadialBasisFunction::Get_RadialBasisValue(type, radius, dist));

      /*--- Add contribution to total coordinate variation ---*/
      for (auto iDim = 0u; iDim < nDim; iDim++) {
        var_coord[iDim] += rbf * InterpCoeff(jNode, iDim);
      }
    }

    /*--- Apply the coordinate variation and resetting the var_coord vector to zero ---*/
    for (auto iDim = 0u; iDim < nDim; iDim++) {
      geometry->nodes->AddCoord(internalNodes[iNode], iDim, var_coord[iDim]);
    }
  }
}

void CRadialBasisFunctionInterpolation::UpdateBoundCoords(CGeometry* geometry, CConfig* config,
                                                          const RADIAL_BASIS& type, const su2double radius) {
  /*--- In case of data reduction, the non-control boundary nodes are treated as if they where internal nodes ---*/
  if (config->GetRBFParam().DataReduction) {
    /*--- Looping over the non selected boundary nodes ---*/
    for (const auto* node : nodes) {
      if (node->GetControl()) continue;
      su2double var_coord[3] = {0.0};

      /*--- Finding contribution of each control node ---*/
      for (auto jNode = 0ul; jNode < nCtrlNodesGlobal; jNode++) {
        /*--- Distance of non-selected boundary node to control node ---*/
        auto dist = GeometryToolbox::Distance(nDim, CtrlCoords[jNode], geometry->nodes->GetCoord(node->GetIndex()));

        /*--- Evaluation of the radial basis function based on the distance ---*/
        auto rbf = SU2_TYPE::GetValue(CRadialBasisFunction::Get_RadialBasisValue(type, radius, dist));

        /*--- Computing and add the resulting coordinate variation ---*/
        for (auto iDim = 0u; iDim < nDim; iDim++) {
          var_coord[iDim] += rbf * InterpCoeff(jNode, iDim);
        }
      }

      /*--- Applying the coordinate variation and resetting the var_coord vector ---*/
      for (auto iDim = 0u; iDim < nDim; iDim++) {
        geometry->nodes->AddCoord(node->GetIndex(), iDim, var_coord[iDim]);
      }
    }
  }

  /*--- Applying the surface deformation, which are stored in the deformation vector ---*/
  for (auto jNode = 0ul; jNode < ctrl_node_indices.size(); jNode++) {
    for (auto iDim = 0u; iDim < nDim; iDim++) {
      geometry->nodes->AddCoord(nodes[ctrl_node_indices[jNode]]->GetIndex(), iDim, CtrlNodeDeformation(jNode, iDim));
    }
  }
}

void CRadialBasisFunctionInterpolation::GetInitMaxErrorNode(CGeometry* geometry, CConfig* config,
                                                            unsigned long& maxErrorNodeLocal,
                                                            su2double& maxErrorLocal) {
  /*--- Set max error to zero ---*/
  maxErrorLocal = 0.0;

  /*--- Loop over the nodes ---*/
  for (auto iNode = 0ul; iNode < nodes.size(); iNode++) {
    /*--- Compute to squared norm of the deformation ---*/
    su2double normSquaredDeformation = GeometryToolbox::SquaredNorm(
        nDim, geometry->vertex[nodes[iNode]->GetMarker()][nodes[iNode]->GetVertex()]->GetVarCoord());

    /*--- In case squared norm deformation is larger than the error, update the error ---*/
    if (normSquaredDeformation > maxErrorLocal) {
      maxErrorLocal = normSquaredDeformation;
      maxErrorNodeLocal = iNode;
    }
  }

  /*--- Account for the possibility of applying the deformation in multiple steps ---*/
  maxErrorLocal = sqrt(maxErrorLocal) / config->GetGridDef_Nonlinear_Iter();
}

void CRadialBasisFunctionInterpolation::SetCtrlNodeCoords(CGeometry* geometry) {
  /*--- The coordinates of all control nodes are made available on all processes ---*/

  /*--- resizing the matrix containing the global control node coordinates ---*/
  CtrlCoords.resize(nCtrlNodesGlobal, nDim);

  /*--- Array containing the local control node coordinates ---*/
  su2activematrix localCoords(ctrl_node_indices.size(), nDim);

  /*--- Storing local control node coordinates ---*/
  for (auto iNode = 0ul; iNode < ctrl_node_indices.size(); iNode++) {
    const auto* coord = geometry->nodes->GetCoord(nodes[ctrl_node_indices[iNode]]->GetIndex());
    for (auto iDim = 0u; iDim < nDim; iDim++) {
      localCoords(iNode, iDim) = coord[iDim];
    }
  }

  /*--- Gathering local control node coordinate sizes on all processes. ---*/
  std::vector<int> LocalCoordsSizes(size);
  int localCoordsSize = localCoords.size();
  SU2_MPI::Allgather(&localCoordsSize, 1, MPI_INT, LocalCoordsSizes.data(), 1, MPI_INT, SU2_MPI::GetComm());

  /*--- Array containing the starting indices for the allgatherv operation */
  std::vector<int> disps(size, 0);

  for (auto iProc = 1; iProc < size; iProc++) {
    disps[iProc] = disps[iProc - 1] + LocalCoordsSizes[iProc - 1];
  }

  /*--- Distributing global control node coordinates among all processes ---*/
  SU2_MPI::Allgatherv(localCoords.data(), localCoordsSize, MPI_DOUBLE, CtrlCoords.data(), LocalCoordsSizes.data(),
                      disps.data(), MPI_DOUBLE, SU2_MPI::GetComm());
}

void CRadialBasisFunctionInterpolation::GetInterpError(CGeometry* geometry, CConfig* config, const RADIAL_BASIS& type,
                                                       const su2double radius, unsigned long& maxErrorNodeLocal,
                                                       su2double& maxErrorLocal) {
  /*--- Array containing the local error ---*/
  su2double localError[3] = {0.0};

  /*--- Magnitude of the local maximum error ---*/
  maxErrorLocal = 0.0;

  /*--- Loop over non-selected boundary nodes ---*/
  for (auto iNode = 0ul; iNode < nodes.size(); iNode++) {
    if (nodes[iNode]->GetControl()) continue;
    /*--- Compute nodal error ---*/
    GetNodalError(geometry, config, type, radius, iNode, localError);

    /*--- Setting error ---*/
    nodes[iNode]->SetError(localError, nDim);

    /*--- Compute error magnitude and update local maximum error if necessary ---*/
    su2double errorMagnitude = GeometryToolbox::Norm(nDim, localError);
    if (errorMagnitude > maxErrorLocal) {
      maxErrorLocal = errorMagnitude;
      maxErrorNodeLocal = iNode;
    }
  }
}

void CRadialBasisFunctionInterpolation::GetNodalError(CGeometry* geometry, CConfig* config, const RADIAL_BASIS& type,
                                                      const su2double radius, unsigned long iNode,
                                                      su2double* localError) {
  /*--- If requested (no by default) impose the surface deflections in increments ---*/
  const su2double VarIncrement = 1.0 / config->GetGridDef_Nonlinear_Iter();

  /*--- If node is part of a moving boundary then the error is defined as the difference
           between the found and prescribed displacements. Thus, here the displacement is substracted from the error
     ---*/
  if (IsDeformationMarker(config, nodes[iNode]->GetMarker())) {
    auto displacement = geometry->vertex[nodes[iNode]->GetMarker()][nodes[iNode]->GetVertex()]->GetVarCoord();

    for (auto iDim = 0u; iDim < nDim; iDim++) {
      localError[iDim] = -displacement[iDim] * VarIncrement;
    }
  } else {
    for (auto iDim = 0u; iDim < nDim; iDim++) {
      localError[iDim] = 0;
    }
  }

  /*--- Resulting displacement from the RBF interpolation is added to the error ---*/

  /*--- Finding contribution of each control node ---*/
  for (auto jNode = 0ul; jNode < nCtrlNodesGlobal; jNode++) {
    /*--- Distance between non-selected boundary node and control node ---*/
    auto dist = GeometryToolbox::Distance(nDim, CtrlCoords[jNode], geometry->nodes->GetCoord(nodes[iNode]->GetIndex()));

    /*--- Evaluation of Radial Basis Function ---*/
    auto rbf = SU2_TYPE::GetValue(CRadialBasisFunction::Get_RadialBasisValue(type, radius, dist));

    /*--- Add contribution to error ---*/
    for (auto iDim = 0u; iDim < nDim; iDim++) {
      localError[iDim] += rbf * InterpCoeff(jNode, iDim);
    }
  }
}

void CRadialBasisFunctionInterpolation::SetCorrection(CGeometry* geometry, CConfig* config, const RADIAL_BASIS& type,
                                                      const vector<unsigned long>& internalNodes) {
  /*--- The non-selected boundary nodes still have a nonzero error once the maximum error falls below the data
    reduction tolerance. This error is applied as correction and interpolated into the volumetric mesh for internal
    nodes that fall within the correction radius. To evaluate whether an internal node falls within the correction
    radius an AD tree is constructed of the boundary nodes, making it possible to determine the distance to the
    nearest boundary node. The selected control nodes are included in the AD tree with zero error, to avoid problems
    with high aspect ratio cells near the considered geometry. ---*/

  /*--- Correction radius, equal to maximum error times a prescribed constant ---*/
  const su2double correctionRadius = config->GetRBFParam().GreedyCorrectionFactor * MaxErrorGlobal;

  /*--- AD tree of all boundary nodes, the IDs are the indices in nodes. Control nodes have zero error. ---*/
  const auto nTreeNodes = nodes.size();

  if (nTreeNodes > 0) {
    /*--- Coordinates and IDs of the boundary nodes. ---*/
    vector<su2double> coordBound(nDim * nTreeNodes);
    vector<unsigned long> pointIDs(nTreeNodes);

    for (auto iNode = 0ul; iNode < nTreeNodes; iNode++) {
      const auto* coord = geometry->nodes->GetCoord(nodes[iNode]->GetIndex());
      pointIDs[iNode] = iNode;
      for (auto iDim = 0u; iDim < nDim; iDim++) {
        coordBound[iNode * nDim + iDim] = coord[iDim];
      }
    }

    /*--- Construction of AD tree ---*/
    CADTPointsOnlyClass boundADT(nDim, nTreeNodes, coordBound.data(), pointIDs.data(), false);

    unsigned long pointID;
    su2double dist;
    int rankID;

    /*--- Interpolation of the correction to the internal nodes that fall within the correction radius ---*/
    for (const auto iPoint : internalNodes) {
      boundADT.DetermineNearestNode(geometry->nodes->GetCoord(iPoint), dist, pointID, rankID);

      /*--- Nearest node is a control node, which has zero error ---*/
      if (nodes[pointID]->GetControl()) continue;

      const auto rbf = SU2_TYPE::GetValue(CRadialBasisFunction::Get_RadialBasisValue(type, correctionRadius, dist));
      const auto* err = nodes[pointID]->GetError();

      for (auto iDim = 0u; iDim < nDim; iDim++) {
        geometry->nodes->AddCoord(iPoint, iDim, -rbf * err[iDim]);
      }
    }
  }

  /*--- Applying the correction to the non-selected boundary nodes ---*/
  for (const auto* node : nodes) {
    if (node->GetControl()) continue;
    const auto* err = node->GetError();
    for (auto iDim = 0u; iDim < nDim; iDim++) {
      geometry->nodes->AddCoord(node->GetIndex(), iDim, -err[iDim]);
    }
  }
}

void CRadialBasisFunctionInterpolation::AddControlNode(unsigned long maxErrorNode) {
  /*--- Addition of node to the reduced set of control nodes ---*/
  const su2double zero[3] = {0.0, 0.0, 0.0};
  nodes[maxErrorNode]->SetControl();
  nodes[maxErrorNode]->SetError(zero, nDim);
  ctrl_node_indices.push_back(maxErrorNode);
}

void CRadialBasisFunctionInterpolation::ComputeNCtrlNodesGlobal() {
  /*--- Determining the global number of control nodes ---*/

  /*--- Local number of control nodes ---*/
  auto local_nControlNodes = ctrl_node_indices.size();

  /*--- Summation of local number of control nodes ---*/
  SU2_MPI::Allreduce(&local_nControlNodes, &nCtrlNodesGlobal, 1, MPI_UNSIGNED_LONG, MPI_SUM, SU2_MPI::GetComm());
}

void CRadialBasisFunctionInterpolation::ClearNodes() {
  for (auto* node : nodes) delete node;
  nodes.clear();
  ctrl_node_indices.clear();
  node_indices.clear();

  nCtrlNodesGlobal = 0;
  MaxErrorGlobal = 0.0;
  DataReductionTolerance = 0.0;
}
