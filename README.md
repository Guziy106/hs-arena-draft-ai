# HS Arena Draft AI（炉石传说地下竞技场 AI 选牌助手 · 极简独立版）

> **不依赖任何第三方记牌器（无需 Overwolf / Firestone / HDT），无需安装 PyTorch，全包不到 9 MB，双击即用！**

基于 **132 万局强化学习（Dr. GRPO）+ 人类 10+ 胜高胜轨迹行为克隆（BC）** 训练的轻量 Set-Transformer 竞技场选牌模型（Draft v1），配合本地透明置顶小悬浮窗，毫秒级自动识别**地下竞技场 / 普通竞技场**的 3 选 1 候选牌、**传说首抓包 3 张配牌**与已选卡组，实时给出 AI 推荐与法力曲线。

---

## 核心特色

- **傻瓜式极简部署**：
  - 推理端采用**纯 NumPy 零框架引擎**（与 PyTorch 数值误差 `< 1e-6`，单步仅 ~6ms），**不需要安装 PyTorch 或显卡驱动**，唯一 Python 依赖只有 `numpy`（~15 MB）。
  - 首次双击 `start.bat` 自动创建隔离环境并安装 `numpy`，后续双击直接静默弹出悬浮窗。
- **双模型智能路由 + 分歧提醒**：
  - **死骑 / 猎人 / 萨满 / 术士 / 战士**：主推强化学习模型 `Draft RL v1`（2,304 局盲测正面胜率较规则选牌器 `+7.03%`，较人类 BC `+4.69%`），并排展示人类 `BC` 概率对照。
  - **圣骑士**：自动路由回人类高胜模型 `Draft BC v1`（新鲜盲测集 Top-1 对齐 `84.09%`，规避圣骑裁判偏科）。
  - **RL / BC 分歧高亮**：当强化学习与人类高手偏好不一致时，顶栏亮起橙色分歧提示条，方便你结合节奏亲自拍板。
- **原生适配国服 & 新版地下竞技场**：
  - 全套国服中文卡名 + 任意英雄皮肤自动识别。
  - 自动读取首抓传说包绑定的 3 张配牌并显示中文名与费用。
  - 选英雄界面自动按 Firestone 地下模式职业胜率排序推荐。
- **严格安全红线**：
  - **严格只读**：C# 探针打开游戏进程仅申请 `PROCESS_VM_READ | PROCESS_QUERY_INFORMATION (0x0410)`，绝不写内存。
  - **零 DLL 注入**：纯外部进程只读扫描，不向 `Hearthstone.exe` 注入任何代码或 DLL。
  - **零自动化操作**：只做悬浮窗展示建议，绝不模拟任何鼠标点击或键盘输入。

---

## 3 步傻瓜上手（Windows x64）

### 前置环境（大多数开发机已自带）
1. **Python 3.10+**（安装时勾选 `Add python.exe to PATH`）：[Python 官网下载](https://www.python.org/downloads/)
2. **.NET 8 Runtime (x64)**（仅供只读探针运行，如果 GitHub Release 提供了免 .NET 绿色版则无需安装）：[.NET 8 官方下载](https://dotnet.microsoft.com/zh-cn/download/dotnet/8.0)

### 启动步骤
1. 下载或克隆本仓库：
   ```bash
   git clone https://github.com/Guziy106/hs-arena-draft-ai.git
   ```
2. **双击 `start.bat`**（首次运行会自动安装 `numpy`，约 5 秒钟，之后自动弹出透明小悬浮窗）。
3. 打开《炉石传说》，进入**地下竞技场 / 普通竞技场**选牌界面，悬浮窗会自动切换显示 3 张候选牌推荐！

> 想不开游戏先看界面效果？安装完成后双击 **`start_demo.bat`** 即可预览地下模式死骑传说首抓包演示界面。

---

## 悬浮窗操作提示

- **拖动位置**：按住悬浮窗顶部标题栏任意空白处即可自由拖动。
- **调整透明度**：点击右上角 `透明` 按钮在 92% / 78% / 62% 三档间循环切换。
- **收起 / 展开**：点击右上角 `收起` 折叠为细条，不影响对局视线。
- **安全退出**：点击 `✕` 关闭悬浮窗，后台只读探针会自动干净退出，零进程残留。

---

## 目录结构

```text
hs-arena-draft-ai/
├── start.bat                 # 一键安装并启动（双击即用）
├── start_demo.bat            # 离线演示模式（无需开炉石）
├── run.py                    # Python 主入口
├── requirements.txt          # 唯一依赖：numpy
├── app/                      # 纯 NumPy 推理引擎 + 特征编码器 + tkinter 悬浮窗
├── models/                   # 精简纯推理权重（RL v1 + BC v1，各 ~2.7 MB）
├── data/                     # 离线语义表、配合字典、国服中文卡名与精简先验（~2.6 MB）
└── probe/                    # x64 严格只读 C# 探针源码与预编译产物
```

---

## 致谢与协议

- 本项目以 **MIT License** 开源，详见 [LICENSE](LICENSE)。
- 底层只读内存探测参考并致谢开源项目 [Zero-to-Heroes/unity-spy-.net4.5](https://github.com/Zero-to-Heroes/unity-spy-.net4.5)（MIT License），详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 统计先验参考 Firestone 公开竞技场统计数据。
- **免责声明**：本项目仅供个人学习与选牌辅助参考，与暴雪娱乐（Blizzard Entertainment）无任何官方关联。
