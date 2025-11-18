# 基本信息

本项目为自己根据论文、参考官方开源代码、在大模型的帮助下，复现出的英文识别的TrOCR模型，可load官方的预训练模型进行训练与微调。 参考的论文、项目等都在这里列出，如有侵权及时联系。

![TrOCR.jpg](/assert%2FTrOCR.jpg)



TrOCR论文：https://arxiv.org/abs/2109.10282

模型官方链接：https://huggingface.co/docs/transformers/model_doc/trocr

官方开源代码：https://github.com/microsoft/unilm/tree/master/trocr  但是trocr是在UniML大项目中的一部分，很难抽离出来。

trocr-base-printed官方下载链接：https://huggingface.co/microsoft/trocr-base-printed/tree/main
已经放在路径：TrOCR\trocr-base-printed

预训练权重各个文件含义，参考博客：https://blog.csdn.net/BigGod139/article/details/150593108




# 项目结构

```
├── TrOCR_NEW/
├── config.py               # 所有配置参数（路径、超参数等）
├── dataset.py              # 数据集类 + 数据增强（合并 data_augmentation）
├── model.py                # 模型加载与配置
├── utils.py                # 通用工具（含日志功能，合并 logger.py）
├── train.py                # 训练逻辑 + 入口（合并 trainer.py）
├── predict.py              # 推理接口 + 入口（合并 inference.py）
├── evaluate.py             # 评估指标 + 入口（合并 metrics.py）
├── requirements.txt        # 依赖库
├── README.md               # 项目说明 
├── models/                 # 保存训练好的模型
└── logs/                   # 训练日志、评估报告
```


# 数据集
我用开源的英文数据集作为测试
```
EngDataset/                 # 数据集根目录
├── train/（images + labels.json）
├── val/（images + labels.json）
└── test/（images + labels.json） # 可选
```


标签的数据结构，labels.json内容是这样的：
```
[
  {
    "file_name": "000915_3.jpg",
    "text": "Safer"
  },
  {
    "file_name": "001681_0.jpg",
    "text": "HOTEL"
  },
  
  ...（图片文件名和标签字符串）
  
  {
    "file_name": "2029_1.png",
    "text": "SWAYAMVARA"
  }
]
```



# 环境配置
requirements.txt文件是我用pip freeze > requirements.txt命令生成的，有很多冗余的、Jupyter 相关的、系统与环境依赖等等。不建议直接pip install -r requirements.txt

最重要的：accelerate, huggingface-hub, tokenizers, transformers, torch , torchvision,  safetensors

运行train.py发现缺啥就安装啥吧

