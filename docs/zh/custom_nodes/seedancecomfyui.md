# 🎬 SeedanceComfyUI

## 🔍 集合概览

| 项目 | 详情 |
| --- | --- |
| 维护方 | [Ace Data Cloud](https://github.com/AceDataCloud) |
| 核对版本 | [0.1.6](https://github.com/AceDataCloud/SeedanceComfyUI/releases/tag/v0.1.6) |
| 分类 | 视频生成与结果查询 |
| 源码 | [SeedanceComfyUI](https://github.com/AceDataCloud/SeedanceComfyUI)（MIT） |

## 📝 功能简介

这组节点把 ComfyUI 接到托管的 Seedance API。生成按用量计费，需要在 ComfyUI 进程中配置服务凭证。可以将提交和查询放在两个工作流中，方便用原任务继续查看进度。

## 📊 节点一览表

| 节点 | 主要功能 | 常用场景 |
| --- | --- | --- |
| Seedance Generate Video | 提交生成，任务未完成时返回任务 ID。 | 按所选模型核对参数和价格后提交一次。 |
| Seedance Retrieve Task | 用给定的 `task_id` 获取状态和已有输出地址。 | 用原任务 ID 恢复中断的工作流。 |
| Seedance Load Video | 将已完成的任务结果转换为 ComfyUI 的原生 `VIDEO` 输出。 | 在支持原生视频的 ComfyUI 中接入 Save Video。 |

## 📑 核心节点详解

### Seedance Generate Video

将请求字段写入 JSON 对象 `parameters_json`，并用节点选项设置模型和操作。[一次提交示例](https://github.com/AceDataCloud/SeedanceComfyUI/blob/v0.1.6/examples/02-submit-once.json) 展示了字段和返回任务 ID 的位置。关闭会话前保存 ID。

### Seedance Retrieve Task

输入原始 `task_id`。输出分别提供任务状态、编号、首个媒体地址和结构化结果。等待中的任务可能没有媒体地址，可以稍后查同一个任务。任务失败时先看返回信息，再决定是否另行提交。

## 🔧 常用工作流组合

从 [Comfy Registry 安装 ace-seedance](https://registry.comfy.org/nodes/ace-seedance)，按软件包说明配置服务凭证。单独打开 [Retrieve Task → Load Video → Save Video](https://github.com/AceDataCloud/SeedanceComfyUI/blob/v0.1.6/examples/03-retrieve-native-media.json) 并输入原始任务 ID。示例有单独的状态预览。媒体输出节点需要支持原生视频的 ComfyUI。
