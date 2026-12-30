# 奶蛙 (Milk Frog) — Codex Desktop Pet 🐸🍞🧪

一个基于「科研奶蛙」形象制作的 **OpenAI Codex Desktop Pet (v2)** 动态桌宠：叼着吐司、背着书包、夹着书本、拎着发光紫色锥形瓶，陪你写代码与跑实验！

![Milk Frog Preview](preview_hero.png)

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

将本仓库中的 `pet.json` 和 `spritesheet.webp` 放入 Codex 桌宠目录即可（**不会影响任何现有记忆、Skill 或配置**）：

### Windows
```powershell
mkdir "$env:USERPROFILE\.codex\pets\milk-frog" -Force
Copy-Item pet.json, spritesheet.webp "$env:USERPROFILE\.codex\pets\milk-frog\"
```

### macOS / Linux
```bash
mkdir -p ~/.codex/pets/milk-frog
cp pet.json spritesheet.webp ~/.codex/pets/milk-frog/
```

然后在 Codex 桌面端中：
1. 输入 `/pet` 唤醒桌宠
2. 打开 **Settings → Appearance → Pets**，点击 **Refresh** 并选择 **「奶蛙」**（若未刷新，完全退出托盘图标后重开即可）

## 自定义重渲染
本仓库附带了完整的 Python 2.5D 程序化精灵图生成器 `generate_pet.py`（依赖 `Pillow` 与 `numpy`）：
```bash
pip install pillow numpy
python3 generate_pet.py
```

## 完整动作帧预览
![Full Spritesheet Preview](preview_sheet.png)
