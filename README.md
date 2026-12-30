# nai-gua — Codex & 豆包 Desktop Pet 🐸🍞🧪

一个基于 `nai-gua` 形象制作的 **3D 黏土风** 动态桌宠，同时兼容 **OpenAI Codex Desktop Pet (v2)** 与 **豆包桌宠（PetAgent / 通用动图）**，内含两套可共存版本：

1. **带吐司版（`milk-frog`）**：仓库根目录（`pet.json` + `spritesheet.webp`）及 `doubao-pet/`
2. **无吐司微笑版（`milk-frog-plain`）**：[`no-toast/`](no-toast/) 目录（内含 Codex v2 与豆包桌宠全套素材）

| 带吐司版 (`milk-frog`) | 无吐司微笑版 (`milk-frog-plain`) |
| :---: | :---: |
| ![Toast Preview](preview_hero.png) | ![No-Toast Preview](no-toast/preview_hero.png) |

## 特性
- **Codex Pets v2 官方规格**：`1536 × 2288` px 透明 RGBA WebP（8 列 × 11 行，单帧 `192 × 208` px）
- **完整动态状态**：
  - `idle`（6 帧）：呼吸起伏、眨眼、吐司微晃
  - `running-right` / `running-left`（各 8 帧）：弹性小跑、书包颠簸、紫液晃动
  - `waving`（4 帧）：笑眼 `^ ^` + 举瓶挥手
  - `jumping`（5 帧）：蓄力起跳 + 星光特效
  - `failed`（8 帧）：晕眩 `× ×` 眼、冒汗发抖、锥形瓶冒紫泡泡
  - `waiting`（6 帧）：抬头张望、轻敲脚尖等待输入
  - `running`（6 帧）：专注摇瓶 + 冒泡星光（AI 工作中）
  - `review`（6 帧）：满意查看 + 金色星光（任务完成）
  - `look 0°–337.5°`（16 帧）：360° 眼神与头部微倾追踪鼠标光标

## 安装方法

### 方式一：OpenAI Codex 桌面端（官方 Codex Pets v2）

将本仓库根目录的 `pet.json` 和 `spritesheet.webp` 放入 Codex 桌宠目录即可（**不会影响任何现有记忆、Skill 或配置**）：

#### Windows
```powershell
mkdir "$env:USERPROFILE\.codex\pets\milk-frog" -Force
Copy-Item pet.json, spritesheet.webp "$env:USERPROFILE\.codex\pets\milk-frog\"
```

#### macOS / Linux
```bash
mkdir -p ~/.codex/pets/milk-frog
cp pet.json spritesheet.webp ~/.codex/pets/milk-frog/
```

然后在 Codex 桌面端中：
1. 输入 `/pet` 唤醒桌宠
2. 打开 **Settings → Appearance → Pets**，点击 **Refresh** 并选择 **「奶蛙」**（若未刷新，完全退出托盘图标后重开即可）

---

### 方式二：豆包桌宠（PetAgent / 通用豆包桌宠）

本仓库已内置完整的豆包桌宠兼容包，位于 [`doubao-pet/`](doubao-pet/)：

#### 1. 豆包桌宠 PetAgent（`CianLaw/pet-agent`）
已配好 `skin.json`、高清透明 `pet.png` 以及自动眨眼帧（`eyes_half.png`、`eyes_closed.png`）：
1. 将 [`doubao-pet/pet-agent/nai-gua/`](doubao-pet/pet-agent/nai-gua/) 整个文件夹复制到 PetAgent 的 `assets/skin/` 目录下（最终路径为 `assets/skin/nai-gua/`）
2. 右键桌宠 → 打开皮肤设置 → 点击 **刷新列表**，选择 **「奶蛙 (nai-gua)」** 即可启用并自动眨眼

#### 2. 豆包任务模式 / Python / Electron 通用桌宠
[`doubao-pet/animations/`](doubao-pet/animations/) 中已拆好高清透明静图 `pet.png` 以及 9 个状态的透明动图（`idle.gif`、`running-right.gif`、`running-left.gif`、`waving.gif`、`jumping.gif`、`failed.gif`、`waiting.gif`、`working.gif`、`review.gif`），可直接替换到对应桌宠的 `assets/` 或贴图目录使用。

## 自定义重渲染
本仓库附带了完整的 Python 2.5D 程序化精灵图生成器 `generate_pet.py`（依赖 `Pillow` 与 `numpy`）：
```bash
pip install pillow numpy
python3 generate_pet.py
```

## 完整动作帧预览
![Full Spritesheet Preview](preview_sheet.png)

## 协议与免责声明（License & Disclaimer）
- **代码与脚本（`build_from_grid.py` / `generate_pet.py`）**：基于 [GNU GPL v3.0](LICENSE) 协议开源。
- **桌宠图片与动画素材**：基于 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 协议共享（署名-非商业性使用-相同方式共享，仅供个人学习与娱乐，**禁止商用**）。
- **免责声明**：本仓库中的桌宠图片由个人使用 AI 生成，原始奶蛙形象版权归原权利人所有，本仓库不主张原角色版权；请勿用于任何商业用途。
