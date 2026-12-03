MonoManiac : General Pipeline for PaIN and MDE/MOGE in general : TODO-list

✅ : completed
🛠️ : in process
❌ : not done, TODO
📌 : pinned for later

- Environment setup                 ✅
        - Vision Models             ✅
            - DinoV3                ✅
        - discriminative MDE        ✅
            - metric                ✅
                - Depth-Pro         ✅
            - relative              ✅
                - DAV2              ✅
        - generative MDE (relative) ✅
            - PPD                   ✅

- Manual Download and Extraction    ✅
    - Structured3D                  ✅
    - WMGStereo-Indoor              ✅
    - WMGStereo-Flying              ✅
    - Hypersim                      ✅
    - IRS                           ✅
    - NYU-Depth-v2                  ✅
    - iBims-1                       ✅
    - HAMMER                        ✅
    - DIODE                         ✅


- File tree data management system ✅

- Format & Standardize Scripts for Train-Val datasets  ✅
    - Standardized Asserts Function                    ✅
    - Hypersim                                         ✅
    - WMGStereo                                        ✅
 
- Visualize standard                                   ✅
    
- Format script for benchmark datasets                 ✅
    - Format Asserts Function                          ✅
    - DIODE                                            ✅
    - Nyu-Depth-V2                                     ✅
    - iBims-1                                          ✅
    - HAMMER                                           ✅

- Neural Network Scripts         ✅
    - DAV2                       ✅
    - Depth-Pro                  ✅
    - Pixel-Perfect Depth        ✅
    - DinoV3                     ✅
    - PaIN Decoder               ✅

- data processing                ✅                        
    - patch process function     ✅
    - process script             ✅
    - shuffle/shard script       ✅

- webdataset script              ✅

- functional                     ✅
    - derivatives                ✅
        - order_1 (fx, fy)       ✅
        - order_2 (lplc)         ✅
    - affinities                 ✅
        - optimal_scale          ✅
            - flat               ✅
            - pcd                ✅
        - optimal_shift          ✅
            - flat               ✅
            - pcd                ✅
        - optimal_scale_shift    ✅
            - flat               ✅
            - pcd                ✅
    - loss                       ✅
        - metric_0               ✅
        - metric_1               ✅
        - metric_2               ✅
        - scale_rel_0            ✅
        - scale_rel_1            ✅
        - scale_rel_2            ✅
    - metric                     ✅
        - relative               ✅
            - delta_1            ✅
            - absRel             ✅
            - patched_chamfer_l1 ✅
        - absolute               ✅
            - delta_1            ✅
            - absRel             ✅
            - patched_chamfer_l1 ✅


- Patch Instance Connectivity addition
    - patch_process                                          ✅
    - process script (+ mirror)                              ✅
        - write                                              ✅
            - add connect                                    ✅
            - add mirror                                     ✅
        - run                                                ✅
    - webdataset update                                      ✅
        - pain new classif head                              ✅
    - new loss function                                      ✅
    - trainer update with new loss function                  ✅
    - graph prediction metric                                ✅
    - add metric logging to trainer                          ✅
    - add predict_continuity_graph method to pain NN         ✅
    - graph prediction visualization                         ✅
    - inference update with graph prediction & visualization ✅

- Graph Interpolation   ✅
- Ray injection attempt ✅


- Methods : config + pipeline  + infer + benchmark (+ train) 🛠️
    - ours_standalone                ✅
        - config          ✅
        - pipeline        ✅
        - infer           ✅
        - benchmark       ✅
        - train           ✅
    - depth-pro           ✅
        - config          ✅   
        - pipeline        ✅
        - infer           ✅
        - benchmark       ✅
    - pixel-perfect-depth ✅ 
        - config          ✅
        - pipeline        ✅
        - infer           ✅
        - benchmark       ✅
    - MOGE2               ❌                                                                                   
        - config          ❌                                                                                   
        - pipeline        ❌                                                                                   
        - infer           ❌                                                                                   
        - benchmark       ❌                                                                                   
    - DAV2                ❌                                                                                   
        - config          ❌                                                                                   
        - pipeline        ❌                                                                                   
        - infer           ❌                                                                                   
        - benchmark       ❌                                                                                   
    - MDA (?)
    - MOGE3 (?)
    - DAV3 (?)

- Root benchmark for processed dataset ✅
- Root benchmark for formated  dataset ✅
- Inference speed benchmark            ❌














-----------------------

(maybe later)

- Environment setup    🧲
        - Vision Models             📌
            - V-JEPA                📌
        - discriminative MDE        📌
            - metric                📌
                - MOGE2             📌
            - relative              📌
                - DAV3              📌
                - UniDepth V2       📌
                - AnyDepth          📌
                - InfiniDepth       📌
        - generative MDE (relative) 📌
            - Marigold              📌
            - DepthFM               📌