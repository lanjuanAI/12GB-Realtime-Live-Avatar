# 第三方组件与上游许可声明（Third-Party Notices）

**本仓库不包含、也不分发任何第三方模型权重。** 运行时由下载脚本从各组件官方源拉取。各第三方组件的使用以其自身许可协议为准；使用本项目即表示你同时遵守下列上游许可协议。所有已核验的协议全文均存放在本仓库 `third_party_licenses/` 目录中。

| 组件 | 用途 | 官方来源 | 许可协议 | 协议全文留档 |
|---|---|---|---|---|
| SoulX-FlashHead（代码） | 模式一：实时口播 | github.com/Soul-AILab/SoulX-FlashHead | Apache-2.0 | `third_party_licenses/SoulX-FlashHead_Apache-2.0.txt` |
| SoulX-FlashHead-1_3B（Pro 权重 + Wan2.1 VAE） | 模式一：实时口播（仅用 Pro + Wan2.1 VAE，全链路 Apache-2.0） | modelscope.cn/models/Soul-AILab/SoulX-FlashHead-1_3B | Apache-2.0 | `third_party_licenses/SoulX-FlashHead_Apache-2.0.txt` |
| Wan2.1 VAE | 模式一：参考图编码 | github.com/Wan-Video/Wan2.1 | Apache-2.0 | `third_party_licenses/Wan2.1_Apache-2.0.txt` |
| LightX2V / LightVAE | 模式一：快速编码 | github.com/ModelTC/LightX2V | Apache-2.0 | `third_party_licenses/LightX2V_Apache-2.0.txt` |
| TAEHV / LightTAE | 模式一：快速解码 | github.com/madebyollin/taehv | MIT | `third_party_licenses/TAEHV_MIT.txt` |
| wav2vec2-base-960h | 模式一：语音特征 | facebook/wav2vec2-base-960h (fairseq) | MIT / Apache-2.0 | `third_party_licenses/Wav2Vec2_MIT.txt` |
| MiniMax-H3（权重） | 模式二：互动直播 | modelscope.cn/models/MiniMax/MiniMax-H3 | MiniMax H3 Community License Agreement | `third_party_licenses/MiniMax-H3_ModelScope_LICENSE.txt` |
| Qwen3-VL（含社区量化版） | 模式二：文字理解 | github.com/QwenLM/Qwen3-VL | Apache-2.0（社区量化版另以对应仓库说明为准） | `third_party_licenses/Qwen3-VL_Apache-2.0.txt` |
| Wan2GP（可选外置推理后端） | 模式二：H3 推理支持 | github.com/deepbeepmeep/Wan2GP | WanGP Community License 2.0 | `third_party_licenses/Wan2GP_LICENSE.txt` |
| Noto Sans SC Bold（随仓字体） | 水印渲染 | github.com/notofonts/noto-cjk | SIL Open Font License 1.1 | `third_party_licenses/NotoSansCJK_OFL-1.1.txt` |

## 模式二（MiniMax-H3 系）上游协议特别提示

依据官方 `MiniMax H3 Community License Agreement` 原文（2026 年 8 月 2 日版，全文见 `third_party_licenses/MiniMax-H3_ModelScope_LICENSE.txt`），使用模式二及其权重时须同时遵守以下核心条款：

1. **地域限制**：欧盟、英国、韩国及美国不在默认授权地域（Applicable Territory）内；上述地区须自行向 MiniMax 申请书面许可；
2. **禁止用于训练其他模型**：不得使用 MiniMax H3 及其输出内容训练、微调或蒸馏除 MiniMax H3 及其衍生模型以外的其他人工智能模型；
3. **署名与合规**：须遵守 MiniMax 协议中的可接受使用政策（AUP），不得侵犯他人肖像/声音权益，对外输出须保留明确的 AI 生成标识；
4. **Wan2GP 许可说明**：如通过 Wan2GP 运行模式二，请同步遵守 `WanGP Community License 2.0`（允许个人与企业内部免费使用，禁止单独转售或白标包装 Wan2GP）。
