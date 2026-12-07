set(cloth_lib "${CMAKE_CURRENT_BINARY_DIR}/NumiNeuralCloth.metallib")
add_custom_command(OUTPUT "${cloth_lib}"
    COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -fno-fast-math -c "${CMAKE_CURRENT_SOURCE_DIR}/NeuralCloth.metal" -o "${CMAKE_CURRENT_BINARY_DIR}/NeuralCloth.air"
    COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -fno-fast-math -c "${CMAKE_CURRENT_SOURCE_DIR}/ClothStep.metal" -o "${CMAKE_CURRENT_BINARY_DIR}/ClothStep.air"
    COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -fno-fast-math -c "${CMAKE_CURRENT_SOURCE_DIR}/Integrator.metal" -o "${CMAKE_CURRENT_BINARY_DIR}/Integrator.air"
    COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -fno-fast-math -c "${CMAKE_CURRENT_SOURCE_DIR}/Preconditioner.metal" -o "${CMAKE_CURRENT_BINARY_DIR}/Preconditioner.air"
    COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -fno-fast-math -c "${CMAKE_CURRENT_SOURCE_DIR}/FingerContact.metal" -o "${CMAKE_CURRENT_BINARY_DIR}/FingerContact.air"
    COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -fno-fast-math -c "${CMAKE_CURRENT_SOURCE_DIR}/Numerical.metal" -o "${CMAKE_CURRENT_BINARY_DIR}/Numerical.air"
    COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -fno-fast-math -c "${CMAKE_CURRENT_SOURCE_DIR}/VertexDescent.metal" -o "${CMAKE_CURRENT_BINARY_DIR}/VertexDescent.air"
    COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -fno-fast-math -c "${CMAKE_CURRENT_SOURCE_DIR}/Newton.metal" -o "${CMAKE_CURRENT_BINARY_DIR}/Newton.air"
    COMMAND xcrun -sdk macosx metallib "${CMAKE_CURRENT_BINARY_DIR}/Newton.air" "${CMAKE_CURRENT_BINARY_DIR}/VertexDescent.air" "${CMAKE_CURRENT_BINARY_DIR}/Numerical.air" "${CMAKE_CURRENT_BINARY_DIR}/FingerContact.air" "${CMAKE_CURRENT_BINARY_DIR}/Preconditioner.air" "${CMAKE_CURRENT_BINARY_DIR}/NeuralCloth.air" "${CMAKE_CURRENT_BINARY_DIR}/ClothStep.air" "${CMAKE_CURRENT_BINARY_DIR}/Integrator.air" -o "${cloth_lib}"
    DEPENDS Tangent.metalh PileCompression.h NeuralCloth.metal ClothStep.metal Integrator.metal ClothTypes.h Closest.h ClothEnergy.h Preconditioner.metal FingerContact.metal Numerical.metal VertexDescent.metal ContactTerms.metalh LocalObjective.metalh Newton.metal VERBATIM)
add_custom_target(numi_cloth_shaders DEPENDS "${cloth_lib}")
set(cloth_identity_inputs ClothPipelineDescriptor.hpp NeuralOptimizer.mm NeuralOptimizer.hpp NeuralCloth.metal ClothEnergy.h Closest.h
    ClothMesh.hpp ClothSolver.mm ClothSolver.hpp ClothTypes.h ClothStep.metal Integrator.metal Preconditioner.metal
    FingerContact.metal ContactTerms.metalh VertexDescent.metal LocalObjective.metalh Newton.metal NewtonEncoder.inc FreeSheet.inc PileCompression.h Tangent.metalh Numerical.metal)
set(cloth_identity "")
foreach(source IN LISTS cloth_identity_inputs)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${source}" digest)
    string(APPEND cloth_identity "${digest}")
endforeach()
string(SHA256 cloth_identity "${cloth_identity}")
add_library(numi_neural_cloth STATIC NeuralOptimizer.mm ClothSolver.mm)
target_compile_definitions(numi_neural_cloth PUBLIC NUMI_CLOTH_CODE_ID="${cloth_identity}")
target_compile_features(numi_neural_cloth PUBLIC cxx_std_20)
target_compile_options(numi_neural_cloth PRIVATE -fobjc-arc)
target_link_libraries(numi_neural_cloth PUBLIC "-framework Foundation" "-framework Metal" "-framework MetalPerformanceShaders")
target_include_directories(numi_neural_cloth PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
add_dependencies(numi_neural_cloth numi_cloth_shaders)
add_executable(numi-nedo-parity parity.mm)
target_link_libraries(numi-nedo-parity PRIVATE numi_neural_cloth)
target_compile_options(numi-nedo-parity PRIVATE -fobjc-arc)
if(BUILD_TESTING)
    add_test(NAME neural_cloth.upstream_parity COMMAND numi-nedo-parity "${cloth_lib}"
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/nedo-fp32.bin" "${CMAKE_CURRENT_SOURCE_DIR}/resources/parity.bin")
endif()

add_executable(numi-cloth-bake EXCLUDE_FROM_ALL bake_cloth_pipelines.mm)
target_compile_options(numi-cloth-bake PRIVATE -fobjc-arc)
target_link_libraries(numi-cloth-bake PRIVATE "-framework Foundation" "-framework Metal")
add_executable(numi-cloth cloth_run.mm)
target_link_libraries(numi-cloth PRIVATE numi_neural_cloth)
target_compile_options(numi-cloth PRIVATE -fobjc-arc)

if(BUILD_TESTING)
    add_executable(numi-free-sheet-cases free_sheet_cases.mm)
    target_link_libraries(numi-free-sheet-cases PRIVATE numi_neural_cloth)
    target_compile_options(numi-free-sheet-cases PRIVATE -fobjc-arc)
    add_test(NAME neural_cloth.translation_guards COMMAND numi-free-sheet-cases "${cloth_lib}"
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/nedo-fp32.bin")
    add_test(NAME neural_cloth.measured_terry_platen COMMAND /usr/bin/python3
        "${CMAKE_CURRENT_SOURCE_DIR}/verify_platen.py" $<TARGET_FILE:numi-cloth> "${cloth_lib}"
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/terry-6883.tsv")
    add_executable(numi-cloth-collisions collision_bench.mm)
    target_link_libraries(numi-cloth-collisions PRIVATE numi_neural_cloth)
    target_compile_options(numi-cloth-collisions PRIVATE -fobjc-arc)
    add_test(NAME neural_cloth.exhaustive_pair_equivalence COMMAND numi-cloth-collisions "${cloth_lib}" 11)
    add_executable(numi-cloth-gradients gradient_check.cpp)
    target_compile_features(numi-cloth-gradients PRIVATE cxx_std_20)
    add_test(NAME neural_cloth.energy_gradients COMMAND numi-cloth-gradients)
endif()

add_executable(numi-cloth-audit geometry_audit.mm)
target_compile_features(numi-cloth-audit PRIVATE cxx_std_20)
target_compile_options(numi-cloth-audit PRIVATE -fobjc-arc)
target_link_libraries(numi-cloth-audit PRIVATE "-framework Foundation")

if(BUILD_TESTING)
    add_test(NAME neural_cloth.grazing_and_crossing COMMAND /usr/bin/python3
        "${CMAKE_CURRENT_SOURCE_DIR}/geometry_cases.py" $<TARGET_FILE:numi-cloth-audit>)
    foreach(scene IN ITEMS drop drape layers press overflow cross rollback fast-pad)
        set(steps 150)
        if(scene MATCHES "overflow|cross|rollback|fast-pad")
            set(steps 1)
        endif()
        add_test(NAME neural_cloth.${scene} COMMAND numi-cloth "${cloth_lib}"
            "${CMAKE_CURRENT_SOURCE_DIR}/resources/nedo-fp32.bin" ${scene} neural 11 ${steps} 12
            "${CMAKE_CURRENT_BINARY_DIR}/${scene}.json")
        if(scene MATCHES "^(drop|drape|layers|press)$")
            add_test(NAME neural_cloth.${scene}.swept_audit COMMAND numi-cloth-audit "${CMAKE_CURRENT_BINARY_DIR}/${scene}.json")
            set_tests_properties(neural_cloth.${scene}.swept_audit PROPERTIES DEPENDS neural_cloth.${scene})
        endif()
    endforeach()
endif()

# The analytical transfer coupons reuse the full solver's existing tetrahedron kernel.
if(BUILD_TESTING AND TARGET numi_deformable_tet)
    add_executable(numi-material-transfer material_transfer.mm)
    target_compile_options(numi-material-transfer PRIVATE -fobjc-arc)
    target_link_libraries(numi-material-transfer PRIVATE numi_neural_cloth numi_temporal_cone_abi)
    add_dependencies(numi-material-transfer numi_deformable_tet)
    add_test(NAME neural_cloth.material_transfer COMMAND numi-material-transfer "${cloth_lib}"
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/nedo-fp32.bin" "${NUMI_DEFORMABLE_TET_METALLIB}")
endif()
