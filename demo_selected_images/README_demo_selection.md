# Web Demo 展示图片筛选说明

本目录中的图片均为从项目已有数据集中复制出的展示副本，未修改原始数据集。缩略图位于 `thumbnails/`，总览图为 `contact_sheet.jpg`。

## 推荐演示顺序

### 1. `01_open_water_clear.jpg`

- 图片文件名：`01_open_water_clear.jpg`
- 原始路径：`/Users/chenyitong/Courses/2026-class/algorithm_analysis_design/adaptive_camouflage/data/raw_final/open_water/open_water_add_024.jpg`
- 推荐展示类别：`open_water`
- 推荐展示顺序：`01_open_water_clear`
- 尺寸：768 x 1024
- 为什么适合展示：画面以大面积蓝色水体和光照渐变为主，纹理较少，主体干扰小，适合作为开阔水域的清晰成功案例。
- 适合讲什么：成功案例：模型应主要关注蓝色水体、低纹理和水下光照渐变。

### 2. `02_coral_typical.jpg`

- 图片文件名：`02_coral_typical.jpg`
- 原始路径：`/Users/chenyitong/Courses/2026-class/algorithm_analysis_design/adaptive_camouflage/data/raw_final/coral/coral_add_003.jpg`
- 推荐展示类别：`coral`
- 推荐展示顺序：`02_coral_typical`
- 尺寸：1920 x 1279
- 为什么适合展示：珊瑚结构占主体，色彩丰富且纹理复杂，能清楚展示 coral 类别的典型视觉特征。
- 适合讲什么：复杂纹理案例：珊瑚礁的高频纹理和丰富颜色适合展示自适应图案生成效果。

### 3. `03_rock_texture.jpg`

- 图片文件名：`03_rock_texture.jpg`
- 原始路径：`/Users/chenyitong/Courses/2026-class/algorithm_analysis_design/adaptive_camouflage/data/raw_final/rock/rock_add_056.jpg`
- 推荐展示类别：`rock`
- 推荐展示顺序：`03_rock_texture`
- 尺寸：1600 x 900
- 为什么适合展示：岩石纹理占据画面主体，灰褐色层理明显，背景主体单一，适合展示岩石环境识别。
- 适合讲什么：纹理案例：岩石层理和暗色纹理适合说明伪装图案如何贴合粗糙背景。

### 4. `04_sand_plain.jpg`

- 图片文件名：`04_sand_plain.jpg`
- 原始路径：`/Users/chenyitong/Courses/2026-class/algorithm_analysis_design/adaptive_camouflage/data/raw_final/sand/sand_add_062.jpg`
- 推荐展示类别：`sand`
- 推荐展示顺序：`04_sand_plain`
- 尺寸：864 x 900
- 为什么适合展示：沙质海底占主体，颜色浅、纹理平滑，没有大型遮挡物，适合作为 sand 类别基础案例。
- 适合讲什么：低纹理案例：沙地背景更平滑，可用于展示模型在低纹理环境下的稳定性。

### 5. `05_seaweed_directional.jpg`

- 图片文件名：`05_seaweed_directional.jpg`
- 原始路径：`/Users/chenyitong/Courses/2026-class/algorithm_analysis_design/adaptive_camouflage/data/raw_final/seaweed/seaweed_add_021.jpg`
- 推荐展示类别：`seaweed`
- 推荐展示顺序：`05_seaweed_directional`
- 尺寸：1400 x 788
- 为什么适合展示：海草/海藻占主体，长条状方向性纹理明显，画面清晰，适合展示 seaweed 类别。
- 适合讲什么：方向性纹理案例：海草床的线性纹理适合解释方向性 camouflage pattern。

### 6. `06_mixed_uncertain_case.jpg`

- 图片文件名：`06_mixed_uncertain_case.jpg`
- 原始路径：`/Users/chenyitong/Courses/2026-class/algorithm_analysis_design/adaptive_camouflage/data/raw_final/open_water/open_water_clean_056.jpg`
- 推荐展示类别：`mixed_case`
- 推荐展示顺序：`06_mixed_uncertain_case`
- 尺寸：474 x 355
- 为什么适合展示：画面同时包含开阔水体、潜水员、礁体/岩石等元素，类别边界不纯，适合作为不确定性展示。
- 适合讲什么：概率混合局限案例：可说明当画面混合多种环境因素时，分类概率和融合图案会更不确定。

## 筛选原则

- 优先选择真实水下环境、画面清晰、分辨率足够、主体类别明确的图片。
- 排除了 dirty/rejected/report/shared 等目录中的图片，避免使用水印、脏样本、报告图、模型生成图或中间结果图。
- 每类选择 1 张最适合 Web Demo 讲解的代表图，另外保留 1 张 mixed_case 用于说明混合场景下分类概率和融合伪装图案的不确定性。