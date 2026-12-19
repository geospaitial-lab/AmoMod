import torch
import segmentation_models_pytorch as smp

class SMPModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.out_name = cfg.output_name
        model = smp.create_model(
            arch=cfg.decoder,
            encoder_name=cfg.encoder,
            encoder_weights=cfg.pretrained_weights,
            in_channels=cfg.num_input_channels,
            classes=1
        )
        self.encoder = model.encoder
        self.decoder = model.decoder
        decoder_out_channels = [m.out_channels for m in model.decoder.modules() if isinstance(m, torch.nn.Conv2d)][-1]

        self.class_head = torch.nn.Conv2d(decoder_out_channels, cfg.num_classes, kernel_size=1)

        self.additional_heads = None
        if cfg.get("additional_outputs") is not None:
            self.additional_heads = torch.nn.ModuleDict(
                {output_cfg["output_name"]: torch.nn.Conv2d(decoder_out_channels,
                                                            output_cfg.num_classes,
                                                            kernel_size=1)
                 for output_cfg in cfg.additional_outputs.values()}
            )

    def forward(self, inputs):
        x = inputs["tensor"]
        B, C, H, W = x.shape

        encoder_out = self.encoder(x)
        decoder_out = self.decoder(encoder_out)

        logits = self.class_head(decoder_out)
        scaled_logits = torch.nn.functional.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        out_dict = {self.out_name: scaled_logits}

        if self.additional_heads is not None:
            for head_out_name, head in self.additional_heads.items():
                head_logits = head(decoder_out)
                scaled_head_logits = torch.nn.functional.interpolate(head_logits, size=(H, W), mode="bilinear",
                                                                     align_corners=False)
                out_dict[head_out_name] = scaled_head_logits

        return out_dict