import torch
import torch.nn as nn

class GlobalMaxPool1d(nn.Module):
    def __init__(self):
        super(GlobalMaxPool1d, self).__init__()
    def forward(self, x):
        output, _ = torch.max(x, dim=1) 
        return output

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # Shared embeddings
        self.embed_seq = nn.Embedding(65+1, 32)
        self.embed_ss = nn.Embedding(75+1, 32)
        self.embed_two = nn.Embedding(7+1, 32)
        self.pep_fc = nn.Linear(3, 32)
        self.prot_fc = nn.Linear(23, 32)

        # Depthwise separable convolution for peptide (128 = 4 * 32 channels)
        self.depthwise_pep = nn.Conv1d(in_channels=128, out_channels=16, kernel_size=5, padding=1, groups=16)
        self.pointwise_pep = nn.Conv1d(in_channels=16, out_channels=5, kernel_size=1)

        # Depthwise Separable Convolution for prot
        self.depthwise_prot = nn.Conv1d(in_channels=128, out_channels=16, kernel_size=3, stride=2, padding=1, groups=16)
        self.pointwise_prot = nn.Conv1d(in_channels=16, out_channels=9, kernel_size=1)

        self.relu = nn.ReLU()
        self.global_max_pooling = GlobalMaxPool1d()
        self.hidden_linear = nn.Linear(14, 8) 
        self.output_linear2 = nn.Linear(8, 1)

        print('CNN')

    def forward(self, x_pep, x_prot, x_pep_ss, x_prot_ss, x_pep_2, x_prot_2, x_pep_dense, x_prot_dense):
        # Peptide
        pep_seq_emb = self.embed_seq(x_pep.long())
        pep_ss_emb = self.embed_ss(x_pep_ss.long())
        pep_2_emb = self.embed_two(x_pep_2.long())
        pep_dense = self.pep_fc(x_pep_dense)

        encode_peptide = torch.cat([pep_seq_emb, pep_ss_emb, pep_2_emb, pep_dense], dim=-1)  
        encode_peptide = encode_peptide.permute(0, 2, 1)
        depth_pep = self.relu(self.depthwise_pep(encode_peptide))
        conv_pep = self.relu(self.pointwise_pep(depth_pep))  
        conv_pep = conv_pep.permute(0, 2, 1)  
        pooled_pep = self.global_max_pooling(conv_pep)  

        # Protein
        prot_seq_emb = self.embed_seq(x_prot.long())
        prot_ss_emb = self.embed_ss(x_prot_ss.long())
        prot_2_emb = self.embed_two(x_prot_2.long())
        prot_dense = self.prot_fc(x_prot_dense)

        encode_protein = torch.cat([prot_seq_emb, prot_ss_emb, prot_2_emb, prot_dense], dim=-1)  
        encode_protein = encode_protein.permute(0, 2, 1)  
        depth_prot = self.relu(self.depthwise_prot(encode_protein))
        conv_prot = self.relu(self.pointwise_prot(depth_prot))  
        conv_prot = conv_prot.permute(0, 2, 1)  
        pooled_prot = self.global_max_pooling(conv_prot)  

        # Concat and predict
        pooled = torch.cat([pooled_pep, pooled_prot], dim=1) 
        hidden = self.hidden_linear(pooled)
        predictions = self.output_linear2(hidden).squeeze(1)

        return predictions

if __name__ == "__main__":
    torch.manual_seed(0)
    batch = 2
    pad_pep = 32
    pad_prot = 512

    model = CNN()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params / 1_000:.3f} K")

    x_pep = torch.randint(0, 65, (batch, pad_pep))
    x_prot = torch.randint(0, 65, (batch, pad_prot))
    x_pep_ss = torch.randint(0, 75, (batch, pad_pep))
    x_prot_ss = torch.randint(0, 75, (batch, pad_prot))
    x_pep_2 = torch.randint(0, 7, (batch, pad_pep))
    x_prot_2 = torch.randint(0, 7, (batch, pad_prot))
    x_pep_dense = torch.randn(batch, pad_pep, 3)
    x_prot_dense = torch.randn(batch, pad_prot, 23)

    with torch.no_grad():
        out = model(x_pep, x_prot, x_pep_ss, x_prot_ss, x_pep_2, x_prot_2, x_pep_dense, x_prot_dense)
    print(f"Forward OK, output shape: {tuple(out.shape)}, dtype: {out.dtype}")
