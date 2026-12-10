# References

External works this repository builds on, with what each is used for. Identifiers (`R-nn`)
are the ones cited in code comments.

## Datasets and tools

- **[R-04]** Caesar, H., Bankiti, V., Lang, A. H., Vora, S., Liong, V. E., Xu, Q., Krishnan, A.,
  Pan, Y., Baldan, G., Beijbom, O. (2020). *nuScenes: A multimodal dataset for autonomous
  driving.* CVPR 2020. arXiv:1903.11027.
  The dataset every label is derived from: ego poses, 3D boxes and attributes, scene descriptions.
- **[R-05]** nuScenes map expansion v1.3 (part of the nuScenes release).
  HD semantic map layers (`drivable_area`, `road_segment`, `lane`, `ped_crossing`, `stop_line`,
  `carpark_area`, `walkway`) plus `connectivity` and lane centrelines: the basis of the
  map-context tags and of the roundabout detector.
- **[R-06]** Yu, F., Chen, H., Wang, X., Xian, W., Chen, Y., Liu, F., Madhavan, V., Darrell, T.
  (2020). *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning.* CVPR 2020.
  arXiv:1805.04687.
  Second dataset for signage: traffic-light boxes with their colour, which nuScenes lacks.
- **[R-10]** nuscenes-devkit (Motional, Apache 2.0). Frustum visibility, `box_velocity`,
  `NuScenesMap`. `box_velocity` returns a global-frame vector, so it is rotated into the ego frame.
- **[R-11]** Shapely / GEOS (BSD-3). STRtree spatial index for map-layer queries.
- **[R-18]** Qian, T., Chen, J., Zhuo, L., Jiao, Y., Jiang, Y.-G. (2024). *NuScenes-QA: A
  Multi-modal Visual Question Answering Benchmark for Autonomous Driving Scenario.* AAAI 2024,
  38(5), pp. 4542–4550. arXiv:2305.14836.
  External benchmark used in `nuscenes_qa.py`.
- **[R-29]** Krajewski, R., Bock, J., Kloeker, L., Eckstein, L. (2018). *The highD Dataset: A
  Drone Dataset of Naturalistic Vehicle Trajectories on German Highways for Validation of
  Highly Automated Driving Systems.* IEEE ITSC 2018.
- **[R-30]** Moers, T., Vater, L., Krajewski, R., Bock, J., Zlocki, A., Eckstein, L. (2022). *The
  exiD Dataset: A Real-World Trajectory Dataset of Highly Interactive Highway Scenarios in
  Germany.* IEEE IV 2022.
  Both cited for coverage: highway merges need highway data, which nuScenes does not contain.

## Scenario-based testing and scenario mining

- **[R-01]** de Gelder, E., Manders, J., Grappiolo, C., Paardekooper, J.-P., Op den Camp, O.,
  De Schutter, B. (2020). *Real-World Scenario Mining for the Assessment of Automated Vehicles.*
  IEEE ITSC 2020. arXiv:2006.00483.
  The methodological ancestor of the deterministic labeller: tag samples, then mine scenarios
  as combinations of tags.
- **[R-02]** Karnchanachari, N., Geromichalos, D., Tan, K. S., Li, N., Eriksen, C., Yaghoubi, S.,
  Mehdipour, N., Bernasconi, G., Fong, W. K., Guo, Y., Caesar, H. (2024). *Towards
  learning-based planning: The nuPlan benchmark for real-world autonomous driving.* IEEE ICRA
  2024. arXiv:2403.04133.
  73 mined scenario types over 1,282 h of driving; the natural next dataset for these rules.
- **[R-03]** Elrofai, H., Worm, D., Op den Camp, O. (2016). *Scenario Identification for
  Validation of Automated Driving Functions.* Advanced Microsystems for Automotive Applications
  2016, Springer, pp. 153–163.
- **[R-12]** Menzel, T., Bagschik, G., Maurer, M. (2018). *Scenarios for Development, Test and
  Validation of Automated Vehicles.* IEEE IV 2018, pp. 1821–1827. DOI 10.1109/IVS.2018.8500406.
  The functional / logical / concrete hierarchy behind the range-valued scenario schema.
- **[R-13]** Scholtes, M., Westhofen, L., Turner, L. R., Lotto, K., Schuldes, M., Weber, H.,
  Wagener, N., Neurohr, C., Bollmann, M. H., Körtke, F., Hiller, J., Hoss, M., Bock, J.,
  Eckstein, L. (2021). *6-Layer Model for a Structured Description and Categorization of Urban
  Traffic and Environment.* IEEE Access 9, pp. 59131–59147. DOI 10.1109/ACCESS.2021.3072739.
- **[R-14]** ISO 34502:2022. *Road vehicles: Test scenarios for automated driving systems:
  Scenario based safety evaluation framework.*
- **[R-15]** ASAM OpenSCENARIO and ASAM OpenDRIVE. Target formats of the scenario export.
- **[R-38]** Davidson, C., Ramanan, D., Peri, N. (2025). *RefAV: Towards Planning-Centric
  Scenario Mining.* arXiv:2505.20981.

## Reference labels and label quality

- **[R-35]** Northcutt, C. G., Athalye, A., Mueller, J. (2021). *Pervasive Label Errors in Test
  Sets Destabilize Machine Learning Benchmarks.* NeurIPS 2021, Datasets and Benchmarks Track.
  arXiv:2103.14749.
- **[R-36]** Neuhaus, Y., Hein, M. (2025). *RePOPE: Impact of Annotation Errors on the POPE
  Benchmark.* arXiv:2504.15707.
  Both change the reference under fixed predictions by correcting wrong labels; the reference
  cost analysis here varies its definition instead.
- **[R-37]** Schäfer, F. R., Gao, Y., Wang, D., Stauner, T., Günnemann, S., Piccinini, M.,
  Schmidt, S., Betz, J. (2026). *EgoDyn-Bench: Evaluating Ego-Motion Understanding in
  Vision-Centric Foundation Models for Autonomous Driving.* ECCV 2026.

## Vision-language models

- **[R-08]** Qwen Team (2025). *Qwen2.5-VL Technical Report.* arXiv:2502.13923. The primary model.
- **[R-34]** Qwen Team (2025). *Qwen3-VL Technical Report.* arXiv:2511.21631. The comparison model.
- **[R-09]** Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). *QLoRA: Efficient
  Finetuning of Quantized LLMs.* NeurIPS 2023. arXiv:2305.14314. 4-bit NF4 quantisation.
- **[R-16]** Zhou, X., Liu, M., Yurtsever, E., Zagar, B. L., Zimmer, W., Cao, H., Knoll, A. C.
  *Vision Language Models in Autonomous Driving: A Survey and Outlook.* IEEE Transactions on
  Intelligent Vehicles. arXiv:2310.14414.
- **[R-17]** Sima, C., Renz, K., Chitta, K., Chen, L., Zhang, H., Xie, C., Beißwenger, J., Luo, P.,
  Geiger, A., Li, H. (2024). *DriveLM: Driving with Graph Visual Question Answering.* ECCV 2024.
  arXiv:2312.14150.
- **[R-19]** Lu, H., Zhong, F. (2024). *Can Vision-Language Models Replace Human Annotators: A
  Case Study with CelebA Dataset.* arXiv:2410.09416. Evidence for VLM auto-labelling.
- **[R-25]** Geng, S., et al. (2025). *JSONSchemaBench: A Rigorous Benchmark of Structured
  Outputs for Language Models.* arXiv:2501.10868.
- **[R-26]** Tam, Z. R., et al. (2024). *Let Me Speak Freely? A Study on the Impact of Format
  Restrictions on Performance of Large Language Models.* arXiv:2408.02442.
  Both inform the single-JSON answer format and the chain-of-thought condition.

## Bird's-eye view and temporal input

- **[R-20]** Choudhary, T., Dewangan, V., Chandhok, S., Priyadarshan, S., Jain, A., Singh, A. K.,
  Srivastava, S., Jatavallabhula, K. M., Krishna, K. M. (2024). *Talk2BEV: Language-enhanced
  Bird's-eye View Maps for Autonomous Driving.* IEEE ICRA 2024. arXiv:2310.02251.
  Converts BEV content to text for a language model; the written-BEV condition is the analogue.
- **[R-21]** Ding, X., Han, J., Xu, H., Liang, X., Zhang, W., Li, X. (2024). *Holistic Autonomous
  Driving Understanding by Bird's-Eye-View Injected Multi-Modal Large Models.* arXiv:2401.00988.
  Injects learned BEV features; contrasted with the drawn-BEV condition.
- **[R-22]** Zhang, W., et al. (2024). *Multimodal Self-Instruct: Synthetic Abstract Image and
  Visual Reasoning Instruction Using Language Model.* EMNLP 2024. arXiv:2407.07053.
  Multimodal models read abstract, non-photographic images poorly, which predicts that a drawn
  BEV may lose to the camera; the written BEV is the control.
- **[R-33]** Li, Z., et al. (2022). *BEVFormer: Learning Bird's-Eye-View Representation from
  Multi-Camera Images via Spatiotemporal Transformers.* ECCV 2022. arXiv:2203.17270.
  The BEV here is rendered from ground truth, an upper bound on what such a perception stack
  could supply.
- **[R-23]** Cannons, K., et al. (2025). *From Segments to Scenes: Temporal Understanding for
  Agentic Autonomous Driving via Vision-Language Models.* arXiv:2512.05277.
- **[R-24]** *ScVLM: Enhancing Vision-Language Model for Safety-Critical Event Understanding.*
  arXiv:2410.00982. Temporal event localisation, the task shape of the storyboard segmentation.

## Methods and regulation

- **[R-31]** Savitzky, A., Golay, M. J. E. (1964). *Smoothing and Differentiation of Data by
  Simplified Least Squares Procedures.* Analytical Chemistry 36(8), 1627–1639. Pose smoothing.
- **[R-32]** Guttman, A. (1984). *R-Trees: A Dynamic Index Structure for Spatial Searching.*
  ACM SIGMOD 1984. The spatial index behind map queries.
- **[R-27]** Regulation (EU) 2024/1689 (the AI Act), Article 10, *Data and data governance*.
  The traceability target that every label resolving to a deterministic derivation answers.
