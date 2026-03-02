import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torchaudio
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from typing import List
import numpy as np
from scipy.interpolate import interp1d

import torch.nn.functional

class SpeakerDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_dir: Path, use_cache: bool = True):
        super().__init__()

        self.wav_files = list(dataset_dir.rglob("*.wav"))
        self.labels = []
        self.cached_data: dict[int, tuple] = {}
        self.use_cache = use_cache

        class2idx = {}
        last_class_idx = -1
        for path in self.wav_files:
            class_name = path.parent.stem

            if class_name not in class2idx:
                last_class_idx += 1
                class2idx[class_name] = last_class_idx
            self.labels.append(class2idx[class_name])

    def __len__(self):
        return len(self.wav_files)

    def __getitem__(self, idx):
        if self.use_cache:
            if idx not in self.cached_data:
                wav, _ = torchaudio.load(self.wav_files[idx])
                self.cached_data[idx] = (idx, wav[0], self.labels[idx])
            return self.cached_data[idx]
        else:
            wav, _ = torchaudio.load(self.wav_files[idx])
            return (idx, wav[0], self.labels[idx])


class StackingSubsampling(torch.nn.Module):
    def __init__(self, stride, feat_in, feat_out):
        super().__init__()
        self.stride = stride
        self.out = torch.nn.Linear(stride * feat_in, feat_out)

    def forward(self, features: torch.Tensor, features_length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = features.size()
        pad_size = (self.stride - (t % self.stride)) % self.stride
        features = torch.nn.functional.pad(features, (0, 0, 0, pad_size))
        _, t, _ = features.size()
        features = torch.reshape(features, (b, t // self.stride, d * self.stride))
        out_features = self.out(features)
        out_length = torch.div(features_length + pad_size, self.stride, rounding_mode="floor")
        return out_features, out_length



class StatisticsPooling(torch.nn.Module):
    @staticmethod
    def get_length_mask(length):
        """
        length: B
        """
        max_len = length.max().long().item()

        mask = torch.arange(max_len, device=length.device, dtype=length.dtype).expand(
            len(length), max_len
        ) < length.unsqueeze(1)

        return mask.to(length.dtype)

    def forward(self, encoded, encoded_len):
        mask = self.get_length_mask(encoded_len).unsqueeze(2)  # B x T x 1

        total = encoded_len.unsqueeze(1)

        avg = (encoded * mask).sum(dim=1) / total

        std = torch.sqrt(
            (mask * (encoded - avg.unsqueeze(dim=1)) ** 2).sum(dim=1) / total
        )

        return torch.cat((avg, std), dim=1)

# собственная реализация класса

class AngularMarginSoftmax(torch.nn.Module):
    def __init__(
        self, embedding_dim: int, num_classes: int, margin: float, scale: float
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale

        self.weight = torch.nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        torch.nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # L2 нормализация
        normalized_embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        normal_weight = torch.nn.functional.normalize(self.weight, p=2, dim=1)

        cosine = torch.nn.functional.linear(normalized_embeddings, normal_weight)
        # # sine = torch.sqrt(1.0 - torch.pow(cosine.detach(), 2))
        # посчёт синуса и косинуса
        # добавила .clamp(0, 1) чтобы не могло быть отрицательных значений из-за погрешность float - не помогло
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m
        # штраф
        # случаи, когда угол слишком большой
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        
        output = cosine.clone()

        batch_size = labels.size(0)
        # Заменяем обычные косинусы на "штрафные"
        output[torch.arange(batch_size), labels] = phi[torch.arange(batch_size), labels]

        # масштабирование -> чтобы было проще видеть различия (проще сравнивать "большие" числа, чем сотые-тысячные и тд)
        output *= self.scale

        return torch.nn.functional.cross_entropy(output, labels)

    # к какому классу вектор ближе всего = максимальный косинус
    def predict(self, embeddings: torch.Tensor) -> torch.Tensor:

        self.eval()
        with torch.no_grad():
            # нормализация L2
            normalized_embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            normalized_weight = torch.nn.functional.normalize(self.weight, p=2, dim=1)
            
            # косинусное сходство
            cosine = torch.nn.functional.linear(normalized_embeddings, normal_weight)
            
            # масштабирование -> чтобы было проще видеть различия (проще сравнивать "большие" числа, чем сотые-тысячные и тд)
            logits = cosine * self.scale
            
            # индекс максимально вероятного класса
            return torch.argmax(logits, dim=1)

class SpecScaler(torch.nn.Module):
    def forward(self, spectrogram):
        return torch.log(spectrogram.clamp_(1e-9, 1e9))


class Conformer(torch.nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.transform = torch.nn.Sequential(
            torchaudio.transforms.MelSpectrogram(
                sample_rate=conf.sample_rate,
                n_fft=conf.n_fft,
                win_length=conf.win_length,
                hop_length=conf.hop_length,
                n_mels=conf.n_mels,
            ),
            SpecScaler(),
        )
        self.subsampling = StackingSubsampling(conf.stride, conf.feat_in, conf.d_model)
        self.backbone = torchaudio.models.Conformer(
            input_dim=conf.d_model,
            num_heads=conf.n_heads,
            ffn_dim=conf.d_model * conf.ff_exp_factor,
            num_layers=conf.n_layers,
            depthwise_conv_kernel_size=conf.kernel_size,
            dropout=conf.dropout,
        )
        self.pooler = StatisticsPooling()
        self.extractor = torch.nn.Sequential(
            torch.nn.Linear(2 * conf.d_model, conf.d_model),
            torch.nn.ELU(),
            torch.nn.Linear(conf.d_model, conf.emb_size),
            torch.nn.ELU(),
        )
        self.proj = torch.nn.Sequential(torch.nn.Linear(conf.emb_size, conf.n_classes))

    def forward(self, wavs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        features = self.transform(wavs)

        features_length = (
            torch.ones(features.shape[0], device=features.device) * features.shape[2]
        ).to(torch.long)

        features = features.transpose(1, 2)  # B x D x T -> B x T x D
        features, features_length = self.subsampling(features, features_length)
        encoded, encoded_len = self.backbone(features, features_length)
        emb = self.pooler(encoded, encoded_len)
        emb = self.extractor(emb)
        scores = self.proj(emb)
        return emb, scores

@dataclass
class ModelParams:
    stride: int = 8
    feat_in: int = 64
    d_model: int = 32
    n_heads: int = 4
    ff_exp_factor: int = 2
    n_layers: int = 2
    kernel_size: int = 5
    dropout: float = 0.0
    emb_size: int = 16
    n_classes: int = 377
    sample_rate: int = 16_000
    n_fft: int = 400
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 64

@dataclass
class ModuleParams:
    dataset_dir: Path
    checkpoints_dir: Path
    log_dir: Path
    model_params: ModelParams
    angular_margin: float | None = None
    angular_scale: float | None = None
    use_cache: bool = True
    device: str = "cuda"
    n_epochs: int = 100
    batch_size: int = 16
    num_workers: int = 3
    learning_rate: float = 1e-2
    loss_function: str = "cross_entropy"  # "cross_entropy" or "angular_margin"
    validation_dir: Path | None = None
    validation_frequency: int = 5


# собственная реализация

# вспомогательная функция для расчёта ERR
# def func(x):

#     return 1.0 - tpr[torch.argmin(torch.abs(torch.from_numpy(thresholds - x)))] - fpr[torch.argmin(torch.abs(torch.from_numpy(thresholds - x)))]


def evaluate(model: torch.nn.Module, dataloader: torch.utils.data.DataLoader, device: str) -> float:
    model.eval()
    
    normalized_embeddings = []
    all_labels = []

    with torch.no_grad():
        for _, wavs, row_labels in tqdm(dataloader, desc="Validating", leave=False):
            # записываем на устройство
            wavs = wavs.to(device)

            # получаю эмбединг
            row_embedding, _ = model(wavs) 
            
            # нормализация L2
            normalized_embedding = torch.nn.functional.normalize(row_embedding, p=2, dim=1)
            
            normalized_embeddings.append(normalized_embedding.cpu())
            all_labels.append(row_labels.cpu())

    normalized_embeddings = torch.cat(normalized_embeddings, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    scores_matrix = torch.mm(normalized_embeddings, normalized_embeddings.t())
    
    # только верхний треугольник без диагонали (уникальные пары)
    num_samples = labels.size(0)
    indices = torch.triu_indices(num_samples, num_samples, offset=1)
    
    scores = scores_matrix[indices[0], indices[1]].numpy()
    
    # аля true/false: 1 - дикторы одинаковые, 0 - дикторы разные
    true_labels = (labels[indices[0]] == labels[indices[1]]).numpy().astype(int)

    # fpr, tpr для расчёта err
    fpr, tpr, _ = roc_curve(true_labels, scores, pos_label=1)
    fnr = 1 - tpr

    # ERR - точка, где FPR == FNR -> FNR - FPR == 0
    # interp1d(fpr, tpr) - для каждого fpr найдёт соответствующее tpr
    # FNR = 1 - TPR = 1 - interp1d(fpr, tpr)(x), где x принадлежит массиву fpr -> FNR - FPR = 1 - interp1d(fpr, tpr)(x) - x = 0
    # brentq - поиск решения уравнения lambda = 0, которое попадает в указанный диапазон
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    
    model.train()

    return eer


def main(conf: ModuleParams) -> None:

    conf.log_dir.mkdir(exist_ok=True, parents=True)
    conf.checkpoints_dir.mkdir(exist_ok=True)

    # print("открываю writer")
    writer = SummaryWriter(log_dir=conf.log_dir)

    dataset = SpeakerDataset(dataset_dir=conf.dataset_dir, use_cache=conf.use_cache)

    train_dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=conf.batch_size, num_workers=conf.num_workers, shuffle=True
    )

    val_dataloader = None
    # print("пытаюсь достать dev")
    if conf.validation_dir and conf.validation_dir.exists():
        # print("папка с dev существует")
        val_dataset = SpeakerDataset(
            dataset_dir=conf.validation_dir, use_cache=conf.use_cache
        )
        val_dataloader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=conf.batch_size,
            num_workers=conf.num_workers,
            shuffle=False,
        )

    n_classes = len(set(dataset.labels))

    model_params = conf.model_params
    model_params = replace(model_params, n_classes=n_classes)

    model = Conformer(model_params).to(conf.device)

    if conf.loss_function == "cross_entropy":
        criterion = torch.nn.CrossEntropyLoss()
    elif conf.loss_function == "angular_margin":
        criterion = AngularMarginSoftmax(
            embedding_dim=model_params.emb_size,
            num_classes=n_classes,
            margin=conf.angular_margin,
            scale=conf.angular_scale,
        ).to(conf.device)
    else:
        raise ValueError(f"Invalid loss function: {conf.loss_function}")

    optim = torch.optim.Adam(params=model.parameters(), lr=conf.learning_rate)

    pbar = tqdm(range(conf.n_epochs), position=0, leave=True)

    global_step = 0

    for epoch in pbar:
        epoch_losses = []
        epoch_correct = 0
        epoch_total = 0
        # print("another epoch:")

        for batch in train_dataloader:
            # print("  another batch:")
            _, wavs, labels = batch

            # print("    model.forward")
            _, scores = model.forward(wavs.to(conf.device))
            # print("    обнуление градиентов")
            optim.zero_grad()
            # print("    вычисление loss")
            loss = criterion(scores, labels.to(conf.device))

            # print("    обратный проброс ошибки")
            loss.backward()
            optim.step()

            predictions = torch.argmax(scores, dim=1)

            correct = (predictions == labels.to(conf.device)).sum().item()
            epoch_correct += correct
            epoch_total += labels.size(0)

            epoch_losses.append(loss.item())

            writer.add_scalar("Loss/Batch", loss.item(), global_step)
            writer.add_scalar("Accuracy/Batch", correct / labels.size(0), global_step)
            writer.add_scalar("Learning_Rate", optim.param_groups[0]["lr"], global_step)

            global_step += 1

            pbar.set_postfix({"batch_loss": f"{loss.item():.2f}"})
            # print("    конец обработки")

        avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
        epoch_accuracy = epoch_correct / epoch_total

        writer.add_scalar("Loss/Epoch", avg_epoch_loss, epoch)
        writer.add_scalar("Accuracy/Epoch", epoch_accuracy, epoch)

        if val_dataloader and (epoch + 1) % conf.validation_frequency == 0:
            print(f"\nRunning validation evaluation at epoch {epoch + 1}...")
            try:
                eer = evaluate(model, val_dataloader, conf.device)
            except NotImplementedError:
                eer = -1
            writer.add_scalar("Validation/EER", eer, epoch)

        # print("сохраняю можедь")
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "loss": avg_epoch_loss,
                "accuracy": epoch_accuracy,
                "loss_function": conf.loss_function,
                "angular_margin": (
                    conf.angular_margin
                    if conf.loss_function == "angular_margin"
                    else None
                ),
                "angular_scale": (
                    conf.angular_scale
                    if conf.loss_function == "angular_margin"
                    else None
                ),
            },
            conf.checkpoints_dir / f"epoch_{epoch + 1}.ckpt",
        )

    writer.close()

if __name__ == "__main__":

    params = ModuleParams(
        dataset_dir=Path("./data/train"),
        use_cache=False,
        checkpoints_dir=Path("./checkpoints"),
        model_params=ModelParams(),
        device="cpu",
        num_workers=1,
        n_epochs=100,
        log_dir=Path("./logs/cross_entropy_hw_test"),
        loss_function="cross_entropy",
        validation_dir=Path("./data/dev"),
        validation_frequency=1,
    )
    main(params)