# 明日方舟 · 雪山降临 · 火车站重建助手

这是《明日方舟》「雪山降临」活动中火车站重建小游戏的 Windows 助手。程序识别回合、地图、任务进度和手牌，规划移动、采集与 COMBO+，并通过置顶浮窗显示每步决策。

## 离线规划

使用 Python 3.12。离线规划只依赖标准库。将下面的最小示例保存为 `game.json`。站点按顺时针排列，初始位置从 0 开始编号。站点可选的 `"blocked": true` 表示耗尽。

```json
{
  "resources": ["结晶", "钢"],
  "sites": [
    {"name": "车站", "resource": "结晶", "base": 3},
    {"name": "钢材点", "resource": "钢", "base": 3},
    {"name": "结晶点", "resource": "结晶", "base": 5}
  ],
  "tasks": [{"requirements": {"钢": 8}, "points": 2}],
  "combo_bonus": {"钢": 2, "结晶": 2},
  "draw_points": [1, 2, 3, 4, 5],
  "hand_size": 4,
  "total_rounds": 2,
  "target": 2,
  "start": {"round": 1, "position": 0, "hand": [1, 2, 3, 4]}
}
```

```powershell
python rebuild_planner.py .\game.json --simulate --seed 1
```

省略 `--simulate` 可只规划当前回合，使用 `--play` 可逐回合输入实际发到的手牌。

## Windows 画面识别与自动点击

使用支持 Tkinter 和 Windows OCR 的 Windows Python 3.12。识别器会从系统加载 Bodoni MT、Arial Bold 和 Segoe UI Bold 字体。

```powershell
python -m pip install -r requirements.txt
$env:ARKNIGHTS_REBUILD_ASSETS = 'C:\path\to\assets'
python rebuild_planner.py .\game.json --screenshot .\screen.png
```

识别需要自行准备 `rebuild_glyphs.json` 和 `rebuild_icons.json`。程序依次在 `ARKNIGHTS_REBUILD_ASSETS` 指定的目录、源码或打包资源所在目录、上一级的 `assets/` 下查找。默认运行配置为 `rebuild_example.json`，也可直接传入配置路径。

以管理员权限运行 `python rebuild_app.py .\game.json`。打开小游戏后，在浮窗点击「开启」，按 `Ctrl+Shift+F10` 中断。浮窗日志保存在内存中。

自动模式会定位当前截图中的牌面、按钮文字和关闭图标，再按识别出的画面区域映射到游戏窗口。它支持缩放、黑边和可识别的宽屏布局。窗口尺寸改变或目标无法可靠识别时会中止当前操作。

## 源码与发布

| 文件 | 职责 |
| --- | --- |
| `rebuild_app.py` | 程序入口和资源定位 |
| `rebuild_planner.py` | 游戏规则、路线搜索和模拟 |
| `rebuild_vision.py` | 画面识别、输入和操作确认 |
| `rebuild_control_glyphs.py` | 用于匹配按钮文字和关闭图标的字形掩模 |
| `rebuild_overlay.py` | 置顶日志、启动和中断控制 |
| `rebuild_icon_templates.py` | 从自备截图更新已有图标模板 |

识别资产、实机记录和 EXE 独立管理。Windows 单文件发布版使用 PyInstaller，运行时会临时解包依赖。打包时需单独提供运行配置和识别资产，并用 `--add-data "rebuild_font_glyphs.json;."` 将仓库里的数字模板一同打包。运行识别无需安装 Bodoni MT、Arial Bold 或 Segoe UI Bold。

## 许可证

项目源码采用 MIT 许可证。游戏及相关素材归各自权利人所有。见 [LICENSE](LICENSE)。
