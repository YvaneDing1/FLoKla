# Human 1:1 Balanced Benchmark Protocol v2

Train固定原train_selected=1的17776样本：8888阳性+8888候选阴性，不重新抽样。Validation693+693，PCG64 seed20261126；Test693+693，PCG64 seed20261127。原始行序候选池均匀不放回抽样，保留最终原行序，所有模型与三个Seed共用。FSWE与M2为同一配置不重复统计。

Best选模仅用未四舍五入的1:1 Validation ROC-AUC；AP只记录，不排序；AUC完全相等保留较早Epoch。模型架构、Loss和优化器保持各自已审计协议。旧AP排序/旧AUC+AP tie规则废弃，不修改历史配置。TransKla augmentation及数据采样RNG应完整恢复。PBertKla需人工确认阶段规则。

建议v2 Early Stopping：保留各模型原有patience/max_epoch，若原来以AUC anchor/min_delta或AP为监视量，则新协议改为与选模一致的严格AUC改善重置patience；最小差值0，无AP参与。此为待审执行规范，不声称历史轨迹已满足。Validation驱动scheduler的模型，不能把旧轨迹简单作为新训练轨迹；若新Validation使学习率/阶段转换发生变化，须从第一个分歧前的完整状态重放，缺少可恢复状态则从头训练。固定epoch scheduler与更新不依赖Validation的模型可先审计已有轨迹。

所有模型冻结后才评价自然Test与平衡Test；Threshold0.5为主，Validation MCC阈值仅补充。三Seed mean±sample SD；Protein-ID配对Bootstrap>=2000次，共享蛋白抽样并保留重复次数，报告有效/无效次数；需要检验时Protein-ID交换单位、三个Seed成组，Holm在预定义比较家族内校正。不得拼接Seed为独立样本。该Test历史暴露和嵌套关系必须披露。

原Human Test已用于17配置/51模型–Seed评价并已开放标签。本次1386位点是原11361位点的嵌套1:1评价子集，绝非全新独立Test。保留原自然比例队列，二者不是两次独立验证。不得用Test选择Checkpoint、架构、超参数或阈值。AP/Precision/F1/ACC受比例影响，1:1指标不代表自然筛选场景。未来模型冻结后统一评价；当前不计算任何Test成绩。