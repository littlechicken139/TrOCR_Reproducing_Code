from transformers import VisionEncoderDecoderModel, TrOCRProcessor
from config import PRETRAINED_MODEL_PATH, MAX_LENGTH, NUM_BEAMS


def load_trocr_model(use_local_weights=True):
    """
    加载TrOCR模型和处理器

    参数:
        use_local_weights: 是否使用本地预训练权重，True则加载config中指定的本地路径，False则从HuggingFace Hub下载

    返回:
        model: 配置好的VisionEncoderDecoderModel实例
        processor: 对应的TrOCRProcessor实例
    """
    # 加载处理器
    if use_local_weights:
        processor = TrOCRProcessor.from_pretrained(PRETRAINED_MODEL_PATH, use_fast=True)
    else:
        processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed", use_fast=True)

    # 加载模型
    if use_local_weights:
        model = VisionEncoderDecoderModel.from_pretrained(PRETRAINED_MODEL_PATH)
    else:
        model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")

    print("---------------------------------------")
    print(model)

    # 关键修复：同时在主配置和生成配置中设置decoder_start_token_id
    # 1. 主配置（解决forward调用时的错误）
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id

    # 2. 生成配置（符合最新版本规范）
    gen_config = model.generation_config
    gen_config.decoder_start_token_id = processor.tokenizer.cls_token_id
    gen_config.pad_token_id = processor.tokenizer.pad_token_id
    gen_config.eos_token_id = processor.tokenizer.sep_token_id
    gen_config.max_length = MAX_LENGTH
    gen_config.num_beams = NUM_BEAMS
    gen_config.early_stopping = True
    gen_config.no_repeat_ngram_size = 3
    gen_config.length_penalty = 2.0

    # 确保词汇表大小匹配
    model.config.vocab_size = model.config.decoder.vocab_size

    print("词表长度：")
    print(model.config.vocab_size)

    return model, processor