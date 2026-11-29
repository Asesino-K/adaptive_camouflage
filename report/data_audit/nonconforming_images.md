# data 图片数据清洗审查报告

审查对象：`data/raw` 五类共 500 张唯一图片；`data/train` 与 `data/test` 是同一批图片的 80/20 拆分副本，因此清洗 raw 后应同步处理对应 split 路径。另检查 `data/demo` 与 `data/sample_images`。

审查标准：必须是海里水下环境的真实摄影；不能是图表、插画、AI生成/明显合成；不能有商业水印、文字覆盖或非还原真实情况的滤镜/调色；画面需要清晰。

## 总览

- raw 唯一图片：500 张
- 建议剔除：235 张
- 建议人工复核：36 张
- 未列入问题清单：229 张

| 类别 | 建议剔除 | 建议复核 | 问题合计 |
|---|---:|---:|---:|
| coral | 45 | 2 | 47 |
| open_water | 26 | 2 | 28 |
| rock | 71 | 2 | 73 |
| sand | 42 | 23 | 65 |
| seaweed | 51 | 7 | 58 |

## 非训练辅助图

- `data/sample_images/test_contact_sheet.jpg`：contact sheet 汇总图，不是单张水下环境样本。
- `data/sample_images/test_100_per_class_contact_sheet.jpg`：contact sheet 汇总图，不是单张水下环境样本。
- `data/demo/open_water_67.jpg`、`data/demo/rock_91.jpg` 基本可作为演示图；`data/demo/seaweed_75.jpg` 是半水面/岸线可见图，如用于严格水下训练建议不用。

## 问题图片明细

### coral

| 处理建议 | raw 路径 | train/test 副本 | 问题原因 |
|---|---|---|---|
| 复核 | `data/raw/coral/coral_01.jpg` | `data/train/coral/coral_01.jpg` | 非典型环境图/有额外标识 |
| 剔除 | `data/raw/coral/coral_15.jpg` | `data/train/coral/coral_15.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_16.jpg` | `data/test/coral/coral_16.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_17.jpg` | `data/train/coral/coral_17.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_18.jpg` | `data/test/coral/coral_18.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_20.jpg` | `data/train/coral/coral_20.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_21.jpg` | `data/train/coral/coral_21.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_26.jpg` | `data/train/coral/coral_26.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_29.jpg` | `data/train/coral/coral_29.jpg` | 疑似AI/插画或明显过度合成 |
| 复核 | `data/raw/coral/coral_30.jpg` | `data/train/coral/coral_30.jpg` | 非典型环境图/有额外标识 |
| 剔除 | `data/raw/coral/coral_34.jpg` | `data/train/coral/coral_34.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_35.jpg` | `data/train/coral/coral_35.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_36.jpg` | `data/train/coral/coral_36.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_37.jpg` | `data/train/coral/coral_37.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_40.jpg` | `data/train/coral/coral_40.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_42.jpg` | `data/train/coral/coral_42.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_43.jpg` | `data/train/coral/coral_43.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_48.jpg` | `data/train/coral/coral_48.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_50.jpg` | `data/train/coral/coral_50.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_55.jpg` | `data/test/coral/coral_55.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_56.jpg` | `data/train/coral/coral_56.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_57.jpg` | `data/train/coral/coral_57.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_58.jpg` | `data/train/coral/coral_58.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_59.jpg` | `data/train/coral/coral_59.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_61.jpg` | `data/train/coral/coral_61.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_62.jpg` | `data/train/coral/coral_62.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_64.jpg` | `data/train/coral/coral_64.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_66.jpg` | `data/train/coral/coral_66.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_67.jpg` | `data/train/coral/coral_67.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_72.jpg` | `data/train/coral/coral_72.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_73.jpg` | `data/train/coral/coral_73.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_75.jpg` | `data/train/coral/coral_75.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_76.jpg` | `data/train/coral/coral_76.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_77.jpg` | `data/train/coral/coral_77.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_79.jpg` | `data/train/coral/coral_79.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_84.jpg` | `data/train/coral/coral_84.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_85.jpg` | `data/train/coral/coral_85.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_90.jpg` | `data/test/coral/coral_90.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_91.jpg` | `data/train/coral/coral_91.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_92.jpg` | `data/train/coral/coral_92.jpg` | 疑似AI/插画或明显过度合成 |
| 剔除 | `data/raw/coral/coral_94.jpg` | `data/train/coral/coral_94.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_95.jpg` | `data/train/coral/coral_95.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_96.jpg` | `data/train/coral/coral_96.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_97.jpg` | `data/train/coral/coral_97.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_98.jpg` | `data/train/coral/coral_98.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_99.jpg` | `data/test/coral/coral_99.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/coral/coral_100.jpg` | `data/train/coral/coral_100.jpg` | 明显商业水印/文字覆盖 |

### open_water

| 处理建议 | raw 路径 | train/test 副本 | 问题原因 |
|---|---|---|---|
| 剔除 | `data/raw/open_water/open_water_10.jpg` | `data/train/open_water/open_water_10.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_20.jpg` | `data/test/open_water/open_water_20.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_28.jpg` | `data/train/open_water/open_water_28.jpg` | 不符合海里开阔水域环境 |
| 剔除 | `data/raw/open_water/open_water_31.jpg` | `data/train/open_water/open_water_31.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_32.jpg` | `data/train/open_water/open_water_32.jpg` | 明显商业水印/文字覆盖 |
| 复核 | `data/raw/open_water/open_water_33.jpg` | `data/train/open_water/open_water_33.jpg` | 清晰度或主体适配度不足 |
| 剔除 | `data/raw/open_water/open_water_41.jpg` | `data/train/open_water/open_water_41.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_50.jpg` | `data/train/open_water/open_water_50.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_52.jpg` | `data/train/open_water/open_water_52.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_53.jpg` | `data/train/open_water/open_water_53.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_55.jpg` | `data/train/open_water/open_water_55.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_62.jpg` | `data/train/open_water/open_water_62.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_64.jpg` | `data/test/open_water/open_water_64.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_73.jpg` | `data/train/open_water/open_water_73.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_74.jpg` | `data/test/open_water/open_water_74.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_79.jpg` | `data/train/open_water/open_water_79.jpg` | 不符合海里开阔水域环境 |
| 剔除 | `data/raw/open_water/open_water_80.jpg` | `data/train/open_water/open_water_80.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_81.jpg` | `data/train/open_water/open_water_81.jpg` | 非真实照片/图表示意 |
| 剔除 | `data/raw/open_water/open_water_82.jpg` | `data/train/open_water/open_water_82.jpg` | 明显商业水印/文字覆盖 |
| 复核 | `data/raw/open_water/open_water_84.jpg` | `data/train/open_water/open_water_84.jpg` | 清晰度或主体适配度不足 |
| 剔除 | `data/raw/open_water/open_water_85.jpg` | `data/train/open_water/open_water_85.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_86.jpg` | `data/test/open_water/open_water_86.jpg` | 非真实照片/图表示意 |
| 剔除 | `data/raw/open_water/open_water_87.jpg` | `data/train/open_water/open_water_87.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_93.jpg` | `data/train/open_water/open_water_93.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/open_water/open_water_94.jpg` | `data/train/open_water/open_water_94.jpg` | 非真实照片/图表示意 |
| 剔除 | `data/raw/open_water/open_water_95.jpg` | `data/test/open_water/open_water_95.jpg` | 非真实照片/图表示意 |
| 剔除 | `data/raw/open_water/open_water_98.jpg` | `data/train/open_water/open_water_98.jpg` | 不符合海里开阔水域环境 |
| 剔除 | `data/raw/open_water/open_water_100.jpg` | `data/test/open_water/open_water_100.jpg` | 明显商业水印/文字覆盖 |

### rock

| 处理建议 | raw 路径 | train/test 副本 | 问题原因 |
|---|---|---|---|
| 复核 | `data/raw/rock/rock_03.jpg` | `data/train/rock/rock_03.jpg` | 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_07.jpg` | `data/train/rock/rock_07.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_08.jpg` | `data/train/rock/rock_08.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_09.jpg` | `data/train/rock/rock_09.jpg` | 明显商业水印/文字覆盖; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_10.jpg` | `data/train/rock/rock_10.jpg` | 明显商业水印/文字覆盖; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_11.jpg` | `data/train/rock/rock_11.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_13.jpg` | `data/train/rock/rock_13.jpg` | 明显商业水印/文字覆盖; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_14.jpg` | `data/train/rock/rock_14.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_15.jpg` | `data/train/rock/rock_15.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_16.jpg` | `data/train/rock/rock_16.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_17.jpg` | `data/test/rock/rock_17.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_18.jpg` | `data/test/rock/rock_18.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_19.jpg` | `data/train/rock/rock_19.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_20.jpg` | `data/train/rock/rock_20.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_21.jpg` | `data/train/rock/rock_21.jpg` | 疑似AI/合成或非自然场景; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_22.jpg` | `data/train/rock/rock_22.jpg` | 明显商业水印/文字覆盖; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_24.jpg` | `data/train/rock/rock_24.jpg` | 疑似AI/合成或非自然场景; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_25.jpg` | `data/train/rock/rock_25.jpg` | 明显商业水印/文字覆盖; 不完全是水下环境 |
| 剔除 | `data/raw/rock/rock_26.jpg` | `data/train/rock/rock_26.jpg` | 疑似AI/合成或非自然场景; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_27.jpg` | `data/test/rock/rock_27.jpg` | 疑似AI/合成或非自然场景; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_28.jpg` | `data/train/rock/rock_28.jpg` | 明显商业水印/文字覆盖; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_29.jpg` | `data/train/rock/rock_29.jpg` | 疑似AI/合成或非自然场景 |
| 剔除 | `data/raw/rock/rock_30.jpg` | `data/train/rock/rock_30.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_31.jpg` | `data/test/rock/rock_31.jpg` | 不完全是水下环境 |
| 剔除 | `data/raw/rock/rock_32.jpg` | `data/train/rock/rock_32.jpg` | 明显商业水印/文字覆盖; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_33.jpg` | `data/test/rock/rock_33.jpg` | 明显商业水印/文字覆盖; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_35.jpg` | `data/train/rock/rock_35.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_36.jpg` | `data/train/rock/rock_36.jpg` | 明显商业水印/文字覆盖; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_38.jpg` | `data/train/rock/rock_38.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_40.jpg` | `data/test/rock/rock_40.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_41.jpg` | `data/train/rock/rock_41.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_42.jpg` | `data/train/rock/rock_42.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_43.jpg` | `data/train/rock/rock_43.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_44.jpg` | `data/train/rock/rock_44.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_46.jpg` | `data/train/rock/rock_46.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_48.jpg` | `data/train/rock/rock_48.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_49.jpg` | `data/train/rock/rock_49.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_50.jpg` | `data/test/rock/rock_50.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_51.jpg` | `data/train/rock/rock_51.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_52.jpg` | `data/train/rock/rock_52.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_53.jpg` | `data/train/rock/rock_53.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_54.jpg` | `data/test/rock/rock_54.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_55.jpg` | `data/train/rock/rock_55.jpg` | 明显商业水印/文字覆盖; 不完全是水下环境 |
| 剔除 | `data/raw/rock/rock_58.jpg` | `data/test/rock/rock_58.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_62.jpg` | `data/train/rock/rock_62.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_63.jpg` | `data/test/rock/rock_63.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_65.jpg` | `data/train/rock/rock_65.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_66.jpg` | `data/train/rock/rock_66.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_67.jpg` | `data/train/rock/rock_67.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_69.jpg` | `data/train/rock/rock_69.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_70.jpg` | `data/train/rock/rock_70.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_71.jpg` | `data/test/rock/rock_71.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_72.jpg` | `data/test/rock/rock_72.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_73.jpg` | `data/train/rock/rock_73.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_76.jpg` | `data/train/rock/rock_76.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_77.jpg` | `data/train/rock/rock_77.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_78.jpg` | `data/train/rock/rock_78.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_79.jpg` | `data/train/rock/rock_79.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_80.jpg` | `data/train/rock/rock_80.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_81.jpg` | `data/train/rock/rock_81.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_83.jpg` | `data/test/rock/rock_83.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_84.jpg` | `data/train/rock/rock_84.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_86.jpg` | `data/train/rock/rock_86.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_88.jpg` | `data/test/rock/rock_88.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_89.jpg` | `data/train/rock/rock_89.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_90.jpg` | `data/train/rock/rock_90.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_92.jpg` | `data/train/rock/rock_92.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_93.jpg` | `data/train/rock/rock_93.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_94.jpg` | `data/train/rock/rock_94.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/rock/rock_97.jpg` | `data/test/rock/rock_97.jpg` | 明显商业水印/文字覆盖; 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_98.jpg` | `data/train/rock/rock_98.jpg` | 明显商业水印/文字覆盖 |
| 复核 | `data/raw/rock/rock_99.jpg` | `data/test/rock/rock_99.jpg` | 类别不纯/主体不是岩石环境 |
| 剔除 | `data/raw/rock/rock_100.jpg` | `data/train/rock/rock_100.jpg` | 疑似AI/合成或非自然场景 |

### sand

| 处理建议 | raw 路径 | train/test 副本 | 问题原因 |
|---|---|---|---|
| 复核 | `data/raw/sand/sand_01.jpg` | `data/train/sand/sand_01.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_03.jpg` | `data/train/sand/sand_03.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_04.jpg` | `data/test/sand/sand_04.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_05.jpg` | `data/test/sand/sand_05.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_07.jpg` | `data/train/sand/sand_07.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_09.jpg` | `data/train/sand/sand_09.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_10.jpg` | `data/train/sand/sand_10.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_13.jpg` | `data/test/sand/sand_13.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_14.jpg` | `data/test/sand/sand_14.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_18.jpg` | `data/train/sand/sand_18.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_19.jpg` | `data/train/sand/sand_19.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_20.jpg` | `data/train/sand/sand_20.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_21.jpg` | `data/train/sand/sand_21.jpg` | 非环境图或类别不纯 |
| 剔除 | `data/raw/sand/sand_22.jpg` | `data/train/sand/sand_22.jpg` | 非水下真实环境 |
| 复核 | `data/raw/sand/sand_23.jpg` | `data/train/sand/sand_23.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_25.jpg` | `data/train/sand/sand_25.jpg` | 非环境图或类别不纯 |
| 剔除 | `data/raw/sand/sand_26.jpg` | `data/train/sand/sand_26.jpg` | 非水下真实环境 |
| 复核 | `data/raw/sand/sand_27.jpg` | `data/test/sand/sand_27.jpg` | 非环境图或类别不纯 |
| 剔除 | `data/raw/sand/sand_28.jpg` | `data/test/sand/sand_28.jpg` | 非水下真实环境 |
| 剔除 | `data/raw/sand/sand_29.jpg` | `data/test/sand/sand_29.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_30.jpg` | `data/train/sand/sand_30.jpg` | 疑似AI/过度合成或滤镜过强 |
| 剔除 | `data/raw/sand/sand_31.jpg` | `data/test/sand/sand_31.jpg` | 疑似AI/过度合成或滤镜过强 |
| 剔除 | `data/raw/sand/sand_33.jpg` | `data/train/sand/sand_33.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_34.jpg` | `data/train/sand/sand_34.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_35.jpg` | `data/test/sand/sand_35.jpg` | 疑似AI/过度合成或滤镜过强 |
| 剔除 | `data/raw/sand/sand_38.jpg` | `data/train/sand/sand_38.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_42.jpg` | `data/train/sand/sand_42.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_43.jpg` | `data/train/sand/sand_43.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_48.jpg` | `data/train/sand/sand_48.jpg` | 明显商业水印/文字覆盖 |
| 复核 | `data/raw/sand/sand_49.jpg` | `data/train/sand/sand_49.jpg` | 清晰度不足或画面浑浊 |
| 剔除 | `data/raw/sand/sand_50.jpg` | `data/train/sand/sand_50.jpg` | 非水下真实环境 |
| 剔除 | `data/raw/sand/sand_52.jpg` | `data/train/sand/sand_52.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_53.jpg` | `data/train/sand/sand_53.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_57.jpg` | `data/train/sand/sand_57.jpg` | 疑似AI/过度合成或滤镜过强 |
| 剔除 | `data/raw/sand/sand_58.jpg` | `data/train/sand/sand_58.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_59.jpg` | `data/train/sand/sand_59.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_61.jpg` | `data/train/sand/sand_61.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_62.jpg` | `data/train/sand/sand_62.jpg` | 明显商业水印/文字覆盖 |
| 复核 | `data/raw/sand/sand_64.jpg` | `data/test/sand/sand_64.jpg` | 清晰度不足或画面浑浊 |
| 剔除 | `data/raw/sand/sand_66.jpg` | `data/train/sand/sand_66.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_68.jpg` | `data/train/sand/sand_68.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_69.jpg` | `data/test/sand/sand_69.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_70.jpg` | `data/train/sand/sand_70.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_72.jpg` | `data/train/sand/sand_72.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_73.jpg` | `data/train/sand/sand_73.jpg` | 明显商业水印/文字覆盖 |
| 复核 | `data/raw/sand/sand_75.jpg` | `data/test/sand/sand_75.jpg` | 清晰度不足或画面浑浊 |
| 剔除 | `data/raw/sand/sand_77.jpg` | `data/train/sand/sand_77.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_80.jpg` | `data/train/sand/sand_80.jpg` | 明显商业水印/文字覆盖; 非环境图或类别不纯 |
| 剔除 | `data/raw/sand/sand_83.jpg` | `data/train/sand/sand_83.jpg` | 疑似AI/过度合成或滤镜过强 |
| 剔除 | `data/raw/sand/sand_84.jpg` | `data/train/sand/sand_84.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_85.jpg` | `data/train/sand/sand_85.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_86.jpg` | `data/test/sand/sand_86.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_87.jpg` | `data/train/sand/sand_87.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_88.jpg` | `data/test/sand/sand_88.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_89.jpg` | `data/train/sand/sand_89.jpg` | 明显商业水印/文字覆盖; 非环境图或类别不纯 |
| 剔除 | `data/raw/sand/sand_90.jpg` | `data/train/sand/sand_90.jpg` | 明显商业水印/文字覆盖 |
| 复核 | `data/raw/sand/sand_91.jpg` | `data/train/sand/sand_91.jpg` | 非环境图或类别不纯 |
| 复核 | `data/raw/sand/sand_92.jpg` | `data/train/sand/sand_92.jpg` | 非环境图或类别不纯 |
| 剔除 | `data/raw/sand/sand_93.jpg` | `data/train/sand/sand_93.jpg` | 疑似AI/过度合成或滤镜过强 |
| 剔除 | `data/raw/sand/sand_94.jpg` | `data/test/sand/sand_94.jpg` | 疑似AI/过度合成或滤镜过强 |
| 剔除 | `data/raw/sand/sand_95.jpg` | `data/train/sand/sand_95.jpg` | 疑似AI/过度合成或滤镜过强 |
| 复核 | `data/raw/sand/sand_97.jpg` | `data/test/sand/sand_97.jpg` | 清晰度不足或画面浑浊 |
| 复核 | `data/raw/sand/sand_98.jpg` | `data/train/sand/sand_98.jpg` | 非环境图或类别不纯 |
| 剔除 | `data/raw/sand/sand_99.jpg` | `data/train/sand/sand_99.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/sand/sand_100.jpg` | `data/train/sand/sand_100.jpg` | 明显商业水印/文字覆盖 |

### seaweed

| 处理建议 | raw 路径 | train/test 副本 | 问题原因 |
|---|---|---|---|
| 复核 | `data/raw/seaweed/seaweed_05.jpg` | `data/train/seaweed/seaweed_05.jpg` | 类别不纯、非典型或清晰度不足 |
| 剔除 | `data/raw/seaweed/seaweed_06.jpg` | `data/train/seaweed/seaweed_06.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_10.jpg` | `data/test/seaweed/seaweed_10.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_11.jpg` | `data/train/seaweed/seaweed_11.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_12.jpg` | `data/train/seaweed/seaweed_12.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_14.jpg` | `data/train/seaweed/seaweed_14.jpg` | 明显商业水印/文字覆盖; 类别不纯、非典型或清晰度不足 |
| 剔除 | `data/raw/seaweed/seaweed_15.jpg` | `data/test/seaweed/seaweed_15.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_18.jpg` | `data/train/seaweed/seaweed_18.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_19.jpg` | `data/train/seaweed/seaweed_19.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_21.jpg` | `data/train/seaweed/seaweed_21.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_22.jpg` | `data/train/seaweed/seaweed_22.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_23.jpg` | `data/train/seaweed/seaweed_23.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_24.jpg` | `data/train/seaweed/seaweed_24.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_27.jpg` | `data/train/seaweed/seaweed_27.jpg` | 非海里水下环境 |
| 复核 | `data/raw/seaweed/seaweed_30.jpg` | `data/train/seaweed/seaweed_30.jpg` | 类别不纯、非典型或清晰度不足 |
| 剔除 | `data/raw/seaweed/seaweed_31.jpg` | `data/test/seaweed/seaweed_31.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_32.jpg` | `data/train/seaweed/seaweed_32.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_34.jpg` | `data/train/seaweed/seaweed_34.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_35.jpg` | `data/train/seaweed/seaweed_35.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_36.jpg` | `data/train/seaweed/seaweed_36.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_37.jpg` | `data/train/seaweed/seaweed_37.jpg` | 非海里水下环境 |
| 剔除 | `data/raw/seaweed/seaweed_38.jpg` | `data/train/seaweed/seaweed_38.jpg` | 非海里水下环境 |
| 剔除 | `data/raw/seaweed/seaweed_40.jpg` | `data/train/seaweed/seaweed_40.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_42.jpg` | `data/train/seaweed/seaweed_42.jpg` | 非海里水下环境 |
| 剔除 | `data/raw/seaweed/seaweed_45.jpg` | `data/train/seaweed/seaweed_45.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_46.jpg` | `data/train/seaweed/seaweed_46.jpg` | 明显商业水印/文字覆盖 |
| 复核 | `data/raw/seaweed/seaweed_49.jpg` | `data/train/seaweed/seaweed_49.jpg` | 类别不纯、非典型或清晰度不足 |
| 剔除 | `data/raw/seaweed/seaweed_50.jpg` | `data/train/seaweed/seaweed_50.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_51.jpg` | `data/train/seaweed/seaweed_51.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_52.jpg` | `data/train/seaweed/seaweed_52.jpg` | 非海里水下环境 |
| 剔除 | `data/raw/seaweed/seaweed_53.jpg` | `data/train/seaweed/seaweed_53.jpg` | 非海里水下环境 |
| 剔除 | `data/raw/seaweed/seaweed_54.jpg` | `data/train/seaweed/seaweed_54.jpg` | 非海里水下环境 |
| 剔除 | `data/raw/seaweed/seaweed_56.jpg` | `data/test/seaweed/seaweed_56.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_57.jpg` | `data/test/seaweed/seaweed_57.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_58.jpg` | `data/train/seaweed/seaweed_58.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_59.jpg` | `data/train/seaweed/seaweed_59.jpg` | 明显商业水印/文字覆盖; 类别不纯、非典型或清晰度不足 |
| 剔除 | `data/raw/seaweed/seaweed_60.jpg` | `data/train/seaweed/seaweed_60.jpg` | 非海里水下环境 |
| 剔除 | `data/raw/seaweed/seaweed_65.jpg` | `data/train/seaweed/seaweed_65.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_66.jpg` | `data/test/seaweed/seaweed_66.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_67.jpg` | `data/train/seaweed/seaweed_67.jpg` | 明显商业水印/文字覆盖 |
| 复核 | `data/raw/seaweed/seaweed_69.jpg` | `data/train/seaweed/seaweed_69.jpg` | 类别不纯、非典型或清晰度不足 |
| 剔除 | `data/raw/seaweed/seaweed_71.jpg` | `data/train/seaweed/seaweed_71.jpg` | 明显商业水印/文字覆盖 |
| 复核 | `data/raw/seaweed/seaweed_75.jpg` | `data/test/seaweed/seaweed_75.jpg` | 类别不纯、非典型或清晰度不足 |
| 剔除 | `data/raw/seaweed/seaweed_77.jpg` | `data/train/seaweed/seaweed_77.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_78.jpg` | `data/train/seaweed/seaweed_78.jpg` | 疑似AI/插画或过度后期 |
| 复核 | `data/raw/seaweed/seaweed_79.jpg` | `data/train/seaweed/seaweed_79.jpg` | 类别不纯、非典型或清晰度不足 |
| 剔除 | `data/raw/seaweed/seaweed_80.jpg` | `data/test/seaweed/seaweed_80.jpg` | 明显商业水印/文字覆盖 |
| 复核 | `data/raw/seaweed/seaweed_82.jpg` | `data/train/seaweed/seaweed_82.jpg` | 类别不纯、非典型或清晰度不足 |
| 剔除 | `data/raw/seaweed/seaweed_84.jpg` | `data/train/seaweed/seaweed_84.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_86.jpg` | `data/train/seaweed/seaweed_86.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_88.jpg` | `data/test/seaweed/seaweed_88.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_90.jpg` | `data/test/seaweed/seaweed_90.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_93.jpg` | `data/test/seaweed/seaweed_93.jpg` | 明显商业水印/文字覆盖 |
| 剔除 | `data/raw/seaweed/seaweed_96.jpg` | `data/train/seaweed/seaweed_96.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_97.jpg` | `data/train/seaweed/seaweed_97.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_98.jpg` | `data/train/seaweed/seaweed_98.jpg` | 疑似AI/插画或过度后期 |
| 剔除 | `data/raw/seaweed/seaweed_99.jpg` | `data/train/seaweed/seaweed_99.jpg` | 明显商业水印/文字覆盖; 类别不纯、非典型或清晰度不足 |
| 剔除 | `data/raw/seaweed/seaweed_100.jpg` | `data/train/seaweed/seaweed_100.jpg` | 明显商业水印/文字覆盖 |
