# 性能实验原件归档

[文件清单](archive-manifest.csv)记录每个原件的历史来源、归档相对路径、字节数与 SHA-256。来源路径是溯源信息，不是读取归档的依赖。原有 Markdown 报告和曲线未移动。

| 实验 | 原始数据 | 如何辨认 |
|---|---|---|
| Stream PCA：OldC / Exact / Fast | [最终测量](stream-pca/raw/handoff-final/measure/)、[成对精度轨迹](stream-pca/raw/handoff-final/accuracy/) | 最终六形状、450 组正式计时和两种主形状的 Nsight Systems 文件。对应[交接优化报告](stream-pca/handoff/report.md)。[初测数据](stream-pca/raw/handoff-preliminary/)是改动前的对照，不与最终组混合。 |
| Stream PCA：动态 / 仅模板 / 静态优化 | [计时与时间线](stream-pca/raw/static-study/run/)、[主点连续复测](stream-pca/raw/static-study/paired/)、[早期动态版追踪](stream-pca/raw/dynamic-profile/) | [尺寸曲线报告](stream-pca/report.md)的主点采用 paired；八个非主点采用 scan。 |
| AttnLSTM：BPTT 深度扫描 | [原始运行日志和核验脚本](attnlstm/raw/depth-eval/) | N=10、16、24、32，各含 15 种网络规模。以日志开头的 `Each cycle` 为准；旧输出的 `Win` 说明行固定显示 10。 |
| AttnLSTM：历史对照和单核分析 | [历史计时](attnlstm/raw/historical/)、[Nsight Compute 报告](attnlstm/raw/profiles/attnlstm_example.ncu-rep) | 保留当时的指标列和计时口径，不拼成同一批实验。 |

归档按原始字节保留编码。`.nsys-rep` 用 Nsight Systems 打开；`.ncu-rep` 用 Nsight Compute 打开。没有复制可从 `.nsys-rep` 导出的 SQLite、副本、冒烟测试的合成计时、可执行文件和普通编译中间件。AttnLSTM 深度实验目录中的构建及重试日志作为该组运行的上下文一并保留。历史工具按原貌保留，可能仍使用旧 `build` 路径；重新测量请使用仓库当前的 [PCA 测试工程](../../test/test-stream-pca/README.md)和 [AttnLSTM benchmark](../../test/test-attnlstm/src/attnlstm_bench.cu)。
