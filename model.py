import torch
import torch.nn as nn

class TransformerVAE2(nn.Module):
    def __init__(self, num_thetas: int = 96, latent_dim: int = 32, hidden_dim: int = 256, nhead: int = 8, num_layers: int = 4, cond_emb_dim: int = 128):
        super().__init__()
        self.num_thetas = num_thetas
        self.latent_dim = latent_dim
        self.cond_emb_dim = cond_emb_dim
        
        # Condition embedding
        self.point_emb = nn.Sequential(
            nn.Linear(3, 64),
            nn.LayerNorm(64),
            nn.GELU()
        )
        self.global_emb = nn.Sequential(
            nn.Linear(64, cond_emb_dim),
            nn.LayerNorm(cond_emb_dim),
            nn.GELU()
        )
        
        # Encoder
        self.token_emb = nn.Linear(1, hidden_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, num_thetas, hidden_dim) * 0.02)
        
        self.cond_to_hidden_enc = nn.Linear(cond_emb_dim, hidden_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim*4, dropout=0.1, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.pool_norm = nn.LayerNorm(hidden_dim)
        self.to_mu_logvar = nn.Linear(hidden_dim, latent_dim * 2)
        
        # Decoder
        self.cond_to_hidden_dec = nn.Linear(cond_emb_dim, hidden_dim)
        self.z_to_tokens_proj = nn.Linear(latent_dim, num_thetas * hidden_dim)
        self.pos_emb_dec = nn.Parameter(torch.randn(1, num_thetas, hidden_dim) * 0.02)
        
        decoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim*4, dropout=0.1, activation='gelu', batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        
        self.to_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1)
        )
        
    def embed_condition(self, c):
        if self.training:
            c = c + torch.randn_like(c) * 0.001
        point_features = self.point_emb(c) # [B, N, 64]
        global_features = torch.max(point_features, dim=1)[0] # [B, 64]
        c_emb = self.global_emb(global_features) # [B, cond_emb_dim]
        return c_emb

    def encode(self, x, c_emb):
        B = x.shape[0]
        x = x.unsqueeze(-1) # [B, 96, 1]
        x = self.token_emb(x) + self.pos_emb # [B, 96, hidden_dim]
        
        c_token = self.cond_to_hidden_enc(c_emb).unsqueeze(1) # [B, 1, hidden_dim]
        tokens = torch.cat([c_token, x], dim=1) # [B, 97, hidden_dim]
        
        encoded = self.encoder(tokens) # [B, 97, hidden_dim]
        pooled = self.pool_norm(encoded[:, 0]) # [B, hidden_dim]
        
        mu, logvar = torch.chunk(self.to_mu_logvar(pooled), 2, dim=-1)
        return mu, logvar
        
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
        
    def decode(self, z, c_emb):
        B = z.shape[0]
        x = self.z_to_tokens_proj(z).view(B, self.num_thetas, -1) # [B, 96, hidden_dim]
        x = x + self.pos_emb_dec
        
        c_token = self.cond_to_hidden_dec(c_emb).unsqueeze(1) # [B, 1, hidden_dim]
        tokens = torch.cat([c_token, x], dim=1) # [B, 97, hidden_dim]
        
        decoded = self.decoder(tokens) # [B, 97, hidden_dim]
        decoded = decoded[:, 1:, :] # [B, 96, hidden_dim]
        
        out = self.to_out(decoded).squeeze(-1) # [B, 96]
        out = torch.clamp(out, min=-3.14, max=3.14)
        return out
        
    def forward(self, x, c):
        c_emb = self.embed_condition(c)
        mu, logvar = self.encode(x, c_emb)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z, c_emb)
        return x_recon, mu, logvar


if __name__ == '__main__':
    import torch
    from torchinfo import summary
    from dataset import PhysicEngineDatasetPTU
    dataset = PhysicEngineDatasetPTU(shuffle_seed=42)
    point_gt, target_theta, _ = dataset[0]
    print(point_gt.unsqueeze(0).shape, target_theta.unsqueeze(0).shape)
    model = TransformerVAE2(num_thetas=176, latent_dim=64)
    summary(model, input_size=((1, 176),(1, 512, 3)))