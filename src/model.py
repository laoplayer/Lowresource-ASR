import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import HubertModel


class HubertCTC(nn.Module):
    """
    HuBERT + CTC

    支持：
    - 微调 HuBERT
    - 指定 hidden layer 做消融实验
    - 获取 HuBERT 输出长度(CTC需要)
    """

    def __init__(
        self,
        vocab_size,
        model_name="facebook/hubert-base-ls960",
        layer=-1,
        freeze=False,
        dropout=0.1,
    ):
        super().__init__()

        print(f"Loading HuBERT: {model_name}")

        self.hubert = HubertModel.from_pretrained(model_name)

        self.layer = layer

        hidden_size = self.hubert.config.hidden_size

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(hidden_size, vocab_size)

        # 是否冻结HuBERT（做消融实验）
        if freeze:
            print("Freeze HuBERT backbone.")
            for p in self.hubert.parameters():
                p.requires_grad = False
        else:
            print("Finetune HuBERT backbone.")

    def forward(self, input_values, attention_mask=None):

        outputs = self.hubert(
            input_values=input_values,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        # 选择使用哪一层hidden state
        if self.layer == -1:
            hidden = outputs.last_hidden_state
        else:
            hidden = outputs.hidden_states[self.layer]

        hidden = self.dropout(hidden)

        logits = self.classifier(hidden)

        log_probs = F.log_softmax(logits, dim=-1)

        return log_probs

    def get_output_lengths(self, input_lengths):
        """
        根据原始语音长度计算HuBERT输出长度
        给CTC使用
        """
        return self.hubert._get_feat_extract_output_lengths(input_lengths)