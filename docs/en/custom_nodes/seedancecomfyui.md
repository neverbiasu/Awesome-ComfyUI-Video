# 🎬 SeedanceComfyUI

## 🔍 Overview

| Item | Details |
| --- | --- |
| Maintainer | [Ace Data Cloud](https://github.com/AceDataCloud) |
| Version checked | [0.1.6](https://github.com/AceDataCloud/SeedanceComfyUI/releases/tag/v0.1.6) |
| Category | Video generation and retrieval |
| Source | [SeedanceComfyUI](https://github.com/AceDataCloud/SeedanceComfyUI) (MIT) |

## 📝 Introduction

This custom-node package connects ComfyUI to the hosted Seedance API. Video generation is metered and requires a credential in the ComfyUI process. The graph can keep submission and lookup separate, so an operator can check an existing job without starting another generation.

## 📊 Node List

| Node | Main function | Common use |
| --- | --- | --- |
| Seedance Generate Video | Starts video generation and exposes the task ID when a job is pending. | Submit a draft once after checking current model parameters and price. |
| Seedance Retrieve Task | Reads the status and any output URLs for the supplied `task_id`. | Resume an interrupted workflow using its original job ID. |
| Seedance Load Video | Converts the result from a completed task into ComfyUI's native `VIDEO` output. | Connect to Save Video on a host with native video support. |

## 📑 Core Node Details

### Seedance Generate Video

The node reads `parameters_json` as a JSON object and exposes model and action selectors. The [submit-once graph](https://github.com/AceDataCloud/SeedanceComfyUI/blob/v0.1.6/examples/02-submit-once.json) illustrates the fields and shows the returned job ID. Keep the ID before closing the session.

### Seedance Retrieve Task

Enter the original `task_id`. The output separates task status, task ID, the first media URL and the structured response. A pending response may contain no media. Query the same task again after a delay and review a failed status before any separate retry.

## 🔧 Common Workflow Combination

Install [ace-seedance in Comfy Registry](https://registry.comfy.org/nodes/ace-seedance) and configure the service credential using the package instructions. In a separate graph, open [Retrieve Task → Load Video → Save Video](https://github.com/AceDataCloud/SeedanceComfyUI/blob/v0.1.6/examples/03-retrieve-native-media.json) and supply the original task ID. The sample graph has a separate status preview. Run the package on a ComfyUI host with native video support to connect its video output.
