# 참고문헌 후보 (서지 확인본, 2026-12-12)

계획서 v2 "인용하는 논문은 쓰기 전에 서지를 하나씩 확인한다"에 따라 만든 목록이다. 양식은 번호식([n])으로 가정했다. 건국대 「논문작성법」 양식은 선배 논문으로 확인한 뒤 맞춘다. 번호는 본문에 처음 나오는 순서로 다시 매긴다.

확인 표시: **웹** = 출판처·arXiv 페이지에서 저자·제목·출판 정보를 확인함. **웹(일부)** = 괄호 안 항목은 확인하지 못함, 그 항목은 빼거나 다시 확인하고 쓴다.

## 2장 이론적 배경

| 키 | 서지 | 쓰는 곳 | 확인 |
|---|---|---|---|
| ross2011 | S. Ross, G. J. Gordon, J. A. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning," *Proc. AISTATS*, PMLR 15, pp. 627–635, 2011. | 2.1 공변량 이동, DAgger | 웹 |
| laskey2017 | M. Laskey, J. Lee, R. Fox, A. Dragan, K. Goldberg, "DART: Noise Injection for Robust Imitation Learning," *Proc. CoRL*, PMLR 78, pp. 143–156, 2017. | 2.1 시연 교란(4.5 운반 시연 근거) | 웹 |
| ho2020 | J. Ho, A. Jain, P. Abbeel, "Denoising Diffusion Probabilistic Models," *Advances in NeurIPS* 33, 2020. | 2.2 DDPM | 웹(일부: 쪽 번호 미확인 → 쪽 없이 쓴다) |
| song2021 | J. Song, C. Meng, S. Ermon, "Denoising Diffusion Implicit Models," *Proc. ICLR*, 2021. | 2.2 추론 단계 4(코드는 DDPM 학습 + DDIM 추론, `diffusion_policy.py`) | 웹 |
| chi2023 | C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel, S. Song, "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion," *Proc. RSS*, 2023 (확장판: *IJRR*, 2024). | 2.2 확산 정책, 행동 청크, 그림 2-1 | 웹(저자 목록은 RSS판 기준, IJRR판은 R. Tedrake 추가) |
| schulman2016 | J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel, "High-Dimensional Continuous Control Using Generalized Advantage Estimation," arXiv:1506.02438 (ICLR 2016). | 2.3 GAE | 웹(일부: ICLR 게재는 검색에서 확인 못 함 → arXiv로 인용하거나 다시 확인) |
| schulman2017 | J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017. | 2.3 PPO 클리핑 목적식 | 웹 |
| johannink2019 | T. Johannink et al., "Residual Reinforcement Learning for Robot Control," *Proc. ICRA*, pp. 6023–6029, 2019. | 2.3 잔차 정책 | 웹 |
| silver2018 | T. Silver, K. Allen, J. Tenenbaum, L. Kaelbling, "Residual Policy Learning," arXiv:1812.06298, 2018. | 2.3 잔차 정책 | 웹 |
| ankile2024 | L. Ankile, A. Simeonov, I. Shenfeld, M. Torne, P. Agrawal, "From Imitation to Refinement – Residual RL for Precise Assembly," arXiv:2407.16677, 2024. | 2.3 ResiP, 그림 2-2 | 웹(학회 게재는 확인 못 함 → arXiv로 인용) |
| bai2025 | S. Bai et al. (Qwen Team), "Qwen3-VL Technical Report," arXiv:2511.21631, 2025. | 2.4 Qwen3-VL | 웹 |
| black2025 | Physical Intelligence et al., "π0.5: a Vision-Language-Action Model with Open-World Generalization," *Proc. CoRL*, PMLR 305, 2025 (arXiv:2504.16054). | 2.4 VLA, 4장 VIVA | 웹 |
| mittal2025 | M. Mittal et al., "Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning," arXiv:2511.04831, 2025. | 2.5 시뮬레이션, 4장 | 웹 |
| wilson1927 | E. B. Wilson, "Probable Inference, the Law of Succession, and Statistical Inference," *J. Amer. Statist. Assoc.*, 22(158), pp. 209–212, 1927. | 2.6 Wilson 신뢰구간 | 웹 |
| mcnemar1947 | Q. McNemar, "Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages," *Psychometrika*, 12(2), pp. 153–157, 1947. | 2.6 McNemar 정확 검정 | 웹 |
| wilcoxon1945 | F. Wilcoxon, "Individual Comparisons by Ranking Methods," *Biometrics Bulletin*, 1(6), pp. 80–83, 1945. | 2.6 Wilcoxon 부호순위 검정 | 웹 |

빠진 것(쓸 경우 확인 후 추가): 트랜스포머(Vaswani et al., NeurIPS 2017), 강화학습 교과서(Sutton & Barto, 2판, 2018), 모델 선택 과적합·승자의 저주(2.6 C1 사례). 2장 분량(8쪽)에 맞춰 넣을지 정한다.

## 3장 관련 연구

| 키 | 서지 | 쓰는 곳 | 확인 |
|---|---|---|---|
| agia2024 | C. Agia, R. Sinha, J. Yang, Z. Cao, R. Antonova, M. Pavone, J. Bohg, "Unpacking Failure Modes of Generative Policies: Runtime Monitoring of Consistency and Progress," *Proc. CoRL*, PMLR 270, pp. 689–723, 2024. (Sentinel) | 3.1 | 웹 |
| landeg2026 | T. Landeg, T. Tambe, "If at First You Don't Succeed, Backtrack: Lightweight Recovery for Frozen VLAs," arXiv:2610.32941, 2026. | 3.1, 3.2, 3.3 (가장 가까운 연구), 5장 되짚기 | 웹 |
| peng2026 | S. Peng, Y. Liao, Y. Cheng, H. Wang, J. Huang, "FoRe: A Force-Guided Framework for Autonomous Grasp Recovery in Vision-Language-Action Models," arXiv:2611.27011, 2026. | 3.1, 3.2 | 웹 |
| bedi2026 | A. Bedi et al., "How Visible Are Silent Manipulation Failures? An Observability Study of False-Success Detection in Simulated Robot Episodes," arXiv:2606.03134, 2026. | 3.1 실패 관측 가능성 | 웹(일부: 공저자 이름 미확인 → arXiv 페이지에서 확인 후 씀) |
| du2023 | Y. Du et al., "Vision-Language Models as Success Detectors," *Proc. CoLLAs*, PMLR 232, pp. 120–136, 2023. | 3.1 VLM 성공 판정 | 웹 |
| duan2025 | J. Duan et al., "AHA: A Vision-Language-Model for Detecting and Reasoning Over Failures in Robotic Manipulation," *Proc. ICLR*, 2025. | 3.1 VLM 실패 판정 | 웹 |
| liu2023 | Z. Liu, A. Bahety, S. Song, "REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction," *Proc. CoRL*, PMLR 229, pp. 3468–3484, 2023. | 3.2 | 웹 |
| huang2022 | W. Huang et al., "Inner Monologue: Embodied Reasoning through Planning with Language Models," *Proc. CoRL*, PMLR 205, pp. 1769–1782, 2022 (PMLR 표기 연도 2023). | 3.2 재계획 | 웹 |

## 표 3-1 비교표 초안 (확인한 내용만)

paper.md의 비교 항목: 감지 신호, 추가 학습 필요 여부, 복구 동작, 복구 가능성 정량화, 판정 오류 비용 분석, 플랫폼. "?"는 검색 요약에서 확인하지 못한 칸이다. 본문을 읽고 채운다.

| 연구 | 감지 신호 | 추가 학습 | 복구 동작 | 복구 가능성 정량화 | 판정 오류 비용 | 플랫폼 |
|---|---|---|---|---|---|---|
| Sentinel [agia2024] | 행동 분포의 시간적 일관성 + VLM 진행 판정 | 일관성 쪽은 통계량(정책 학습 없음) | 없음(감지만) | ? | ? | 확산 정책, 모바일 매니퓰레이션, 시뮬레이션·실물 |
| Backtrack [landeg2026] | 고정 VLA 내부 특징 + 실패 예측 헤드 | 헤드 학습(결과 라벨이 붙은 롤아웃) | 최근 팔 동작을 거꾸로 재생한 뒤 정책에 다시 맡김 | 하지 않음(paper.md §B) | 오경보의 폐루프 비용은 직접 재지 않음(paper.md §B) | LIBERO 시뮬레이션, SmolVLA·π0.5·π0-FAST |
| FoRe [peng2026] | 힘 신호 + 그리퍼 명령 상태 | 단계별 정책 + 실패 후 상태에서 국소 RL로 다듬은 재시도 정책 | 재시도 정책으로 전환 | ? | ? | ? |
| Bedi [bedi2026] | 고유감각 vs 시각(관측 가능성 분석) | 해당 없음(방법 제안 아님) | 없음 | 해당 없음 | 해당 없음 | 시뮬레이션 |
| AHA [duan2025] | 미세조정한 VLM(실패 이유 설명) | VLM 미세조정(FailGen 합성 데이터) | 하위 시스템에서 활용 | ? | ? | 시뮬레이션 학습, 실물 데이터셋 평가 |
| REFLECT [liu2023] | 다중 감각 요약 + LLM | 없음(LLM 사용) | 수정 계획 생성 | ? | ? | AI2THOR, UR5e |
| 본 연구 | 실행 피드백(접촉력·그리퍼) / VLM / Fusion | 판정·복구에는 없음(S2), S3·S4 스킬은 재학습 | 재시작 / 되짚기 / 선택형 | 함(복구 가능 비율, 상한) | 함(NoisyGT 곡선 + 실제 판정기) | Isaac Sim, LeKiwi 모바일 매니퓰레이터 |
