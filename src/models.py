"""Proje 4 (UCI HAR) için 4 farklı derin öğrenme mimarisi (PyTorch).

Karşılaştırılan yaklaşımlar:
1. HAR1DCNN      : Ham 9-kanallı zaman serisi (128, 9) üzerinde çok katmanlı 1B Evrişimli Ağ (1D-CNN).
2. HARBiLSTM     : Ham 9-kanallı zaman serisi (128, 9) üzerinde 2 katmanlı Çift Yönlü LSTM (BiLSTM).
3. HARCNNBiLSTM  : Ham 9-kanallı zaman serisi (128, 9) üzerinde Hibrit 1D-CNN + BiLSTM + Zamansal Dikkat (Temporal Attention).
4. HARFeatureMLP : 561 el yapımı zaman/frekans özniteliği (561,) üzerinde Derin Çok Katmanlı Algılayıcı (MLP).
                   Uçtan uca ham zaman serisi derin öğrenmesi ile klasik öznitelik mühendisliği karşılaştırması sağlar.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import NUM_CHANNELS, NUM_CLASSES, NUM_FEATURES


class HAR1DCNN(nn.Module):
    """Ham zaman serisi için 3 bloklu 1D-CNN + Çift Havuzlama (Avg + Max Pooling)."""

    def __init__(
        self,
        in_channels: int = NUM_CHANNELS,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Blok 1: Yerel kısa dönemli sensör örüntüleri (5 adım = 0.10 sn)
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 128 -> 64
            nn.Dropout(0.20),
            # Blok 2: Orta ölçekli adım/hareket motifleri
            nn.Conv1d(64, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 64 -> 32
            nn.Dropout(0.25),
            # Blok 3: Yüksek seviyeli zamansal öznitelikler
            nn.Conv1d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        # Ortalama havuzlama statik yerçekimi/duruş bilgisini,
        # Maksimum havuzlama ise yürüyüş/merdiven tepe ivmelerini korur.
        self.classifier = nn.Sequential(
            nn.Linear(256 * 2, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T=128, C=9) -> Conv1d için (B, C=9, T=128)
        x = x.transpose(1, 2)
        h = self.features(x)  # (B, 256, 32)
        avg_pool = h.mean(dim=-1)
        max_pool = h.max(dim=-1).values
        pooled = torch.cat([avg_pool, max_pool], dim=-1)  # (B, 512)
        return self.classifier(pooled)


class HARBiLSTM(nn.Module):
    """Ham zaman serisi için 2 katmanlı Çift Yönlü LSTM (BiLSTM)."""

    def __init__(
        self,
        in_channels: int = NUM_CHANNELS,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.30 if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T=128, C=9)
        out, _ = self.lstm(x)  # (B, 128, 256)
        out = self.norm(out)
        mean_pool = out.mean(dim=1)
        max_pool = out.max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=-1)  # (B, 512)
        return self.classifier(pooled)


class TemporalAttention(nn.Module):
    """Toplamsal zamansal dikkat (Bahdanau-benzeri) mekanizması.

    Her zaman adımına öğrenilebilir bir önem ağırlığı atayarak modelin
    2.56 saniyelik pencerenin hangi anlarına odaklandığını yorumlanabilir kılar.
    """

    def __init__(self, hidden_dim: int, attn_dim: int = 128) -> None:
        super().__init__()
        self.score_net = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1),
        )

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # h: (B, T, D)
        scores = self.score_net(h)  # (B, T, 1)
        weights = torch.softmax(scores, dim=1)  # (B, T, 1)
        context = torch.sum(h * weights, dim=1)  # (B, D)
        return context, weights.squeeze(-1)  # (B, D), (B, T)


class HARCNNBiLSTM(nn.Module):
    """Hibrit 1D-CNN + BiLSTM + Zamansal Dikkat (Temporal Attention) mimarisi.

    1D-CNN katmanları yerel gürültüyü bastırıp kısa ölçekli hareket özelliklerini çıkarırken
    diziyi 128 adımdan 32 adıma indirger; BiLSTM uzun dönemli bağlamı modeller;
    Temporal Attention kritik zaman adımlarını ağırlıklandırarak sınıflandırmayı güçlendirir.
    """

    def __init__(
        self,
        in_channels: int = NUM_CHANNELS,
        hidden_size: int = 128,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.cnn_stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 128 -> 64
            nn.Dropout(0.20),
            nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 64 -> 32
            nn.Dropout(0.25),
        )
        self.bilstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.30,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.attention = TemporalAttention(hidden_size * 2, attn_dim=128)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # x: (B, 128, 9)
        feat = self.cnn_stem(x.transpose(1, 2))  # (B, 128, 32)
        seq = feat.transpose(1, 2)  # (B, 32, 128)
        lstm_out, _ = self.bilstm(seq)  # (B, 32, 256)
        lstm_out = self.norm(lstm_out)
        context, attn_weights = self.attention(lstm_out)  # (B, 256), (B, 32)
        logits = self.classifier(context)
        if return_attention:
            return logits, attn_weights
        return logits


class HARFeatureMLP(nn.Module):
    """561 el yapımı zaman/frekans özniteliği üzerinde Derin MLP referans modeli."""

    def __init__(
        self,
        in_features: int = NUM_FEATURES,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.40,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(128, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


MODEL_SPECS: dict[str, dict[str, str]] = {
    "1d_cnn": {
        "display_name": "1D-CNN (Ham Sinyal)",
        "input_type": "raw",
        "description": "3 bloklu 1B Evrişimli Sinir Ağı + Avg/Max Havuzlama",
    },
    "bilstm": {
        "display_name": "BiLSTM (Ham Sinyal)",
        "input_type": "raw",
        "description": "2 katmanlı Çift Yönlü LSTM + LayerNorm",
    },
    "cnn_bilstm_attn": {
        "display_name": "CNN-BiLSTM-Attention (Ham Sinyal)",
        "input_type": "raw",
        "description": "Hibrit 1D-CNN + BiLSTM + Zamansal Dikkat Mekanizması",
    },
    "mlp_561": {
        "display_name": "Derin MLP (561 Öznitelik)",
        "input_type": "features",
        "description": "561 zaman/frekans özniteliği üzerinde BatchNorm+Dropout MLP",
    },
}


def build_model(model_key: str) -> nn.Module:
    """Anahtar ada göre ilgili PyTorch modelini oluşturur."""
    builders = {
        "1d_cnn": HAR1DCNN,
        "bilstm": HARBiLSTM,
        "cnn_bilstm_attn": HARCNNBiLSTM,
        "mlp_561": HARFeatureMLP,
    }
    if model_key not in builders:
        raise ValueError(f"Bilinmeyen model anahtarı: '{model_key}'. Seçenekler: {list(builders)}")
    return builders[model_key]()


def count_trainable_parameters(model: nn.Module) -> int:
    """Eğitilebilir toplam parametre sayısını döndürür."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
