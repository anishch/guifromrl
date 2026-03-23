import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


# =========================================================
# Config
# =========================================================

@dataclass
class PolicyConfig:
    vocab_size: int = 30522
    text_max_len: int = 64
    text_dim: int = 256

    image_channels: int = 3
    image_size: int = 224
    vision_dim: int = 256

    dom_input_dim: int = 128
    dom_hidden_dim: int = 256
    use_dom: bool = False

    fused_dim: int = 512
    hidden_dim: int = 512

    num_action_types: int = 4   # click, type, scroll, stop
    max_type_tokens: int = 32   # for type action head


# =========================================================
# Text Encoder
# =========================================================

class TextEncoder(nn.Module):
    """
    Simple text encoder:
    token ids -> embedding -> bidirectional GRU -> pooled instruction embedding

    Replaceable with:
      - DistilBERT / BERT
      - T5 encoder
      - frozen LLM embedding model
    """
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.token_emb = nn.Embedding(config.vocab_size, config.text_dim)
        self.gru = nn.GRU(
            input_size=config.text_dim,
            hidden_size=config.text_dim,
            batch_first=True,
            bidirectional=True
        )
        self.proj = nn.Linear(2 * config.text_dim, config.text_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            seq_feats: [B, T, D]
            pooled:    [B, D]
        """
        x = self.token_emb(input_ids)                     # [B, T, D]
        seq_feats, _ = self.gru(x)                        # [B, T, 2D]
        seq_feats = self.proj(seq_feats)                  # [B, T, D]

        if attention_mask is None:
            pooled = seq_feats.mean(dim=1)
        else:
            mask = attention_mask.unsqueeze(-1).float()   # [B, T, 1]
            pooled = (seq_feats * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

        return seq_feats, pooled


# =========================================================
# Vision Encoder
# =========================================================

class VisionEncoder(nn.Module):
    """
    Lightweight CNN encoder for screenshots.

    Input:
        image: [B, 3, H, W]

    Output:
        spatial_feats: [B, N, D]
        pooled:        [B, D]
    """
    def __init__(self, config: PolicyConfig):
        super().__init__()
        D = config.vision_dim

        self.cnn = nn.Sequential(
            nn.Conv2d(config.image_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, D, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )

    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.cnn(image)                            # [B, D, H', W']
        B, D, H, W = feat.shape
        spatial_feats = feat.flatten(2).transpose(1, 2)  # [B, N, D], N = H'*W
        pooled = spatial_feats.mean(dim=1)               # [B, D]
        return spatial_feats, pooled


# =========================================================
# Optional DOM Encoder
# =========================================================

class DOMEncoder(nn.Module):
    """
    Encodes a precomputed DOM feature vector or structured GUI metadata.

    Example DOM features:
      - element count
      - focused element type
      - URL embedding
      - accessibility features
      - flattened element table features
    """
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.dom_input_dim, config.dom_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.dom_hidden_dim, config.vision_dim),
        )

    def forward(self, dom_features: torch.Tensor) -> torch.Tensor:
        return self.net(dom_features)  # [B, D]


# =========================================================
# Cross-Attention Fusion
# =========================================================

class CrossAttentionFusion(nn.Module):
    """
    Lets instruction attend to GUI spatial features and vice versa.

    We use text pooled embedding as a query over GUI tokens.
    """
    def __init__(self, dim: int, fused_dim: int):
        super().__init__()
        self.query_proj = nn.Linear(dim, dim)
        self.key_proj = nn.Linear(dim, dim)
        self.value_proj = nn.Linear(dim, dim)

        self.out = nn.Sequential(
            nn.Linear(2 * dim, fused_dim),
            nn.ReLU(),
            nn.Linear(fused_dim, fused_dim),
        )

    def forward(
        self,
        text_pooled: torch.Tensor,     # [B, D]
        gui_tokens: torch.Tensor       # [B, N, D]
    ) -> torch.Tensor:
        q = self.query_proj(text_pooled).unsqueeze(1)     # [B, 1, D]
        k = self.key_proj(gui_tokens)                     # [B, N, D]
        v = self.value_proj(gui_tokens)                   # [B, N, D]

        attn_scores = torch.matmul(q, k.transpose(-1, -2)) / (k.size(-1) ** 0.5)  # [B, 1, N]
        attn_weights = F.softmax(attn_scores, dim=-1)
        attended_gui = torch.matmul(attn_weights, v).squeeze(1)  # [B, D]

        fused = torch.cat([text_pooled, attended_gui], dim=-1)   # [B, 2D]
        return self.out(fused)                                   # [B, fused_dim]


# =========================================================
# Policy Head
# =========================================================

class GUIActionHead(nn.Module):
    """
    Outputs a structured GUI action.

    Action type:
      0 = click
      1 = type
      2 = scroll
      3 = stop

    For simplicity:
      - click head predicts normalized x,y in [0,1]
      - scroll head predicts dx, dy
      - type head predicts a short token sequence logits
    """
    def __init__(self, config: PolicyConfig):
        super().__init__()
        H = config.hidden_dim
        FUSED = config.fused_dim

        self.shared = nn.Sequential(
            nn.Linear(FUSED, H),
            nn.ReLU(),
            nn.Linear(H, H),
            nn.ReLU(),
        )

        self.action_type_head = nn.Linear(H, config.num_action_types)

        self.click_head = nn.Linear(H, 2)      # normalized (x, y)
        self.scroll_head = nn.Linear(H, 2)     # (dx, dy)

        self.type_context = nn.Linear(H, H)
        self.type_head = nn.Linear(H, config.vocab_size * config.max_type_tokens)

        self.value_head = nn.Linear(H, 1)      # for PPO / actor-critic

        self.config = config

    def forward(self, fused: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.shared(fused)

        action_type_logits = self.action_type_head(h)            # [B, A]
        click_xy = torch.sigmoid(self.click_head(h))             # [B, 2]
        scroll = self.scroll_head(h)                             # [B, 2]

        type_logits = self.type_head(self.type_context(h))
        type_logits = type_logits.view(
            fused.size(0),
            self.config.max_type_tokens,
            self.config.vocab_size
        )                                                        # [B, L, V]

        value = self.value_head(h).squeeze(-1)                   # [B]

        return {
            "action_type_logits": action_type_logits,
            "click_xy": click_xy,
            "scroll": scroll,
            "type_logits": type_logits,
            "value": value,
        }


# =========================================================
# Full Text-Conditioned GUI Policy
# =========================================================

class TextConditionedGUIPolicy(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.config = config

        self.text_encoder = TextEncoder(config)
        self.vision_encoder = VisionEncoder(config)
        self.dom_encoder = DOMEncoder(config) if config.use_dom else None

        self.fusion = CrossAttentionFusion(
            dim=config.vision_dim,
            fused_dim=config.fused_dim
        )
        self.policy_head = GUIActionHead(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        image: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        dom_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids:      [B, T]
            image:          [B, 3, H, W]
            attention_mask: [B, T]
            dom_features:   [B, dom_input_dim]

        Returns:
            dict of action outputs
        """
        _, text_pooled = self.text_encoder(input_ids, attention_mask)      # [B, D]
        gui_tokens, gui_pooled = self.vision_encoder(image)                # [B, N, D], [B, D]

        if self.config.use_dom and dom_features is not None:
            dom_emb = self.dom_encoder(dom_features)                       # [B, D]
            gui_tokens = torch.cat([gui_tokens, dom_emb.unsqueeze(1)], dim=1)

        fused = self.fusion(text_pooled, gui_tokens)                       # [B, fused_dim]
        outputs = self.policy_head(fused)
        outputs["state_embedding"] = fused
        outputs["gui_pooled"] = gui_pooled
        outputs["text_pooled"] = text_pooled
        return outputs


# =========================================================
# Losses
# =========================================================

def imitation_loss(
    outputs: Dict[str, torch.Tensor],
    action_type: torch.Tensor,
    click_xy_target: Optional[torch.Tensor] = None,
    scroll_target: Optional[torch.Tensor] = None,
    type_token_targets: Optional[torch.Tensor] = None,
    type_token_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Supervised behavior cloning loss.

    action_type: [B]
    click_xy_target: [B, 2] normalized to [0, 1]
    scroll_target: [B, 2]
    type_token_targets: [B, L]
    type_token_mask: [B, L]
    """
    losses = {}

    losses["action_type"] = F.cross_entropy(
        outputs["action_type_logits"], action_type
    )

    total = losses["action_type"]

    click_mask = (action_type == 0)
    if click_xy_target is not None and click_mask.any():
        click_loss = F.mse_loss(
            outputs["click_xy"][click_mask],
            click_xy_target[click_mask]
        )
        losses["click"] = click_loss
        total = total + click_loss

    scroll_mask = (action_type == 2)
    if scroll_target is not None and scroll_mask.any():
        scroll_loss = F.mse_loss(
            outputs["scroll"][scroll_mask],
            scroll_target[scroll_mask]
        )
        losses["scroll"] = scroll_loss
        total = total + scroll_loss

    type_mask = (action_type == 1)
    if type_token_targets is not None and type_mask.any():
        logits = outputs["type_logits"][type_mask]              # [B', L, V]
        targets = type_token_targets[type_mask]                 # [B', L]

        ce = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none"
        ).view_as(targets)

        if type_token_mask is not None:
            mask = type_token_mask[type_mask].float()
            type_loss = (ce * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            type_loss = ce.mean()

        losses["type"] = type_loss
        total = total + type_loss

    losses["total"] = total
    return losses


# =========================================================
# PPO v1: mask TYPE (index 1) so only click / scroll / stop are used
# =========================================================

ACTION_TYPE_INDEX_TYPE = 1  # 0=click, 1=type, 2=scroll, 3=stop


def get_masked_action_type_logits(logits: torch.Tensor) -> torch.Tensor:
    """
    Mask out TYPE so PPO never samples it. Use the same masked logits for
    sampling, old logprob, new logprob, and entropy.
    """
    out = logits.clone()
    out[..., ACTION_TYPE_INDEX_TYPE] = -1e9
    return out


def action_log_prob_ppo_v1(
    outputs: Dict[str, torch.Tensor],
    action_type: torch.Tensor,
    click_xy: torch.Tensor,
    scroll: torch.Tensor,
    *,
    std_click: float = 0.2,
    std_scroll: float = 1.0,
) -> torch.Tensor:
    """
    Factorized log prob of (action_type, click_xy, scroll) under the policy.
    Only includes terms for the chosen action type:
      click: log p(action_type) + log p(click_xy)
      scroll: log p(action_type) + log p(scroll)
      stop:   log p(action_type) only
    click_xy should be in [0, 1]; scroll in policy (raw) units.
    Returns [B] or scalar.
    """
    masked = get_masked_action_type_logits(outputs["action_type_logits"])
    dist_type = torch.distributions.Categorical(logits=masked)
    log_prob_type = dist_type.log_prob(action_type)

    # Continuous: Normal(mean=policy_output, std=fixed)
    log_prob_click = torch.distributions.Normal(
        outputs["click_xy"], std_click
    ).log_prob(click_xy).sum(dim=-1)
    log_prob_scroll = torch.distributions.Normal(
        outputs["scroll"], std_scroll
    ).log_prob(scroll).sum(dim=-1)

    # Mask by action type: 0=click, 2=scroll, 3=stop
    is_click = action_type == 0
    is_scroll = action_type == 2
    log_prob = log_prob_type
    if is_click.any():
        log_prob = log_prob + torch.where(is_click, log_prob_click, torch.zeros_like(log_prob))
    if is_scroll.any():
        log_prob = log_prob + torch.where(is_scroll, log_prob_scroll, torch.zeros_like(log_prob))
    return log_prob


def entropy_action_type_ppo_v1(logits: torch.Tensor) -> torch.Tensor:
    """
    Entropy of the masked action-type distribution. [B] or scalar.
    MVP: action-type entropy only; continuous (click_xy, scroll) entropy is not included.
    """
    masked = get_masked_action_type_logits(logits)
    return torch.distributions.Categorical(logits=masked).entropy()


# =========================================================
# Action Sampling Utility
# =========================================================

@torch.no_grad()
def sample_action(outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Samples an action from policy outputs.
    """
    action_dist = torch.distributions.Categorical(logits=outputs["action_type_logits"])
    action_type = action_dist.sample()  # [B]

    return {
        "action_type": action_type,
        "click_xy": outputs["click_xy"],
        "scroll": outputs["scroll"],
        "type_token_ids": outputs["type_logits"].argmax(dim=-1),
    }


@torch.no_grad()
def sample_action_ppo_v1(
    outputs: Dict[str, torch.Tensor],
    *,
    std_click: float = 0.2,
    std_scroll: float = 1.0,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Sample action with TYPE masked out. Returns (action_dict, log_prob).
    action_dict has action_type, click_xy, scroll (tensors, batch dim).
    click_xy is sampled from Normal(mean, std_click) clamped to [0,1];
    scroll from Normal(mean, std_scroll).
    """
    masked = get_masked_action_type_logits(outputs["action_type_logits"])
    action_type = torch.distributions.Categorical(logits=masked).sample()

    # Click: sample around policy mean, clamp to [0, 1]
    mean_click = outputs["click_xy"]
    click_xy = mean_click + std_click * torch.randn_like(mean_click, device=mean_click.device)
    click_xy = click_xy.clamp(0.0, 1.0)

    # Scroll: sample around policy mean
    mean_scroll = outputs["scroll"]
    scroll = mean_scroll + std_scroll * torch.randn_like(mean_scroll, device=mean_scroll.device)

    log_prob = action_log_prob_ppo_v1(
        outputs, action_type, click_xy, scroll,
        std_click=std_click, std_scroll=std_scroll,
    )
    action = {
        "action_type": action_type,
        "click_xy": click_xy,
        "scroll": scroll,
    }
    return action, log_prob


# =========================================================
# Example Usage
# =========================================================

if __name__ == "__main__":
    config = PolicyConfig(use_dom=True)
    model = TextConditionedGUIPolicy(config)

    B = 4
    T = 16
    H = W = 224

    batch = {
        "input_ids": torch.randint(0, config.vocab_size, (B, T)),
        "attention_mask": torch.ones(B, T),
        "image": torch.randn(B, 3, H, W),
        "dom_features": torch.randn(B, config.dom_input_dim),

        "action_type": torch.randint(0, config.num_action_types, (B,)),
        "click_xy_target": torch.rand(B, 2),
        "scroll_target": torch.randn(B, 2),
        "type_token_targets": torch.randint(0, config.vocab_size, (B, config.max_type_tokens)),
        "type_token_mask": torch.ones(B, config.max_type_tokens),
    }

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        image=batch["image"],
        dom_features=batch["dom_features"],
    )

    losses = imitation_loss(
        outputs=outputs,
        action_type=batch["action_type"],
        click_xy_target=batch["click_xy_target"],
        scroll_target=batch["scroll_target"],
        type_token_targets=batch["type_token_targets"],
        type_token_mask=batch["type_token_mask"],
    )

    print("Losses:")
    for k, v in losses.items():
        print(k, float(v))

    sampled = sample_action(outputs)
    print("\nSampled action types:", sampled["action_type"])