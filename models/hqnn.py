"""HQCNN v3 with configurable quantum depth via n_quantum_layers."""
import torch
import torch.nn as nn
import random
import numpy
import pennylane as qml
from pennylane import numpy as np
from pennylane.qnn import TorchLayer

def set_seed(seed=42):
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator

class GlobalMaxPool1d(nn.Module):
    def __init__(self):
        super(GlobalMaxPool1d, self).__init__()
    def forward(self, x):
        output, _ = torch.max(x, 1)
        return output

n_qubits_feat = 5
n_qubits_prot = 9
n_qubits_qcnn = 8
dev_feat = qml.device("default.qubit", wires=n_qubits_feat)
dev_prot = qml.device("default.qubit", wires=n_qubits_prot)
dev_qcnn = qml.device("default.qubit", wires=n_qubits_qcnn)


def create_quantum_circuit(n_qubits, n_layers, dev, measure_first_only=False):
    @qml.qnode(dev, interface="torch")
    def quantum_circuit(inputs, weights):
        qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True, pad_with=0)
        for layer in range(n_layers):
            for qubit in range(n_qubits):
                qml.RX(weights[qubit, layer, 0], wires=qubit)
                qml.RY(weights[qubit, layer, 1], wires=qubit)
                qml.RZ(weights[qubit, layer, 2], wires=qubit)
            for qubit in range(n_qubits):
                qml.CRX(weights[qubit, layer, 3], wires=[qubit, (qubit + 1) % n_qubits])
        if measure_first_only:
            return qml.expval(qml.PauliZ(0))
        else:
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    return quantum_circuit


def conv_unitary(params, wires):
    a, b = wires
    qml.CRX(-np.pi/2, wires=[a, b])
    qml.RY(params[0], wires=a)
    qml.RY(params[1], wires=b)
    qml.CRX(-np.pi/2, wires=[b, a])
    qml.RZ(params[2], wires=a)
    qml.RZ(params[3], wires=b)


def pool_unitary(params, wires):
    a, b = wires
    qml.CRX(-np.pi/2, wires=[a, b])
    qml.RY(params[0], wires=a)
    qml.RY(params[1], wires=b)
    qml.CRX(-np.pi/2, wires=[a, b])
    qml.RZ(params[2], wires=a)
    qml.RZ(params[3], wires=b)
    qml.CRX(-np.pi/2, wires=[a, b])
    qml.RZ(-np.pi/2, wires=b)


@qml.qnode(dev_qcnn, interface="torch")
def build_qcnn_circuit(params, inputs):
    conv_params = params[:28].reshape(7, 4)
    pool_params = params[28:56].reshape(7, 4)
    qml.AmplitudeEmbedding(features=inputs, wires=range(8), normalize=True, pad_with=0.)
    conv_iter = iter(conv_params)
    pool_iter = iter(pool_params)
    for i in range(0, 7, 2):
        conv_unitary(next(conv_iter), [i, i+1])
    for a, b in [(0,1), (2,3), (4,5), (6,7)]:
        pool_unitary(next(pool_iter), [a, b])
    qml.SWAP([1,2])
    qml.SWAP([4,5])
    qml.SWAP([5,7])
    for a, b in [(2,3), (4,5)]:
        conv_unitary(next(conv_iter), [a, b])
    for a, b in [(2,3), (4,5)]:
        pool_unitary(next(pool_iter), [a, b])
    qml.SWAP([4,5])
    conv_unitary(next(conv_iter), [3,4])
    pool_unitary(next(pool_iter), [3,4])
    return qml.expval(qml.PauliZ(4))


class QuantumLayer(nn.Module):
    def __init__(self, n_qubits, n_layers=3, measure_first_only=False, generator=None):
        super(QuantumLayer, self).__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        if n_qubits == n_qubits_feat or n_qubits == n_qubits_prot:
            weight_shapes = {"weights": (n_qubits, n_layers, 4)}
            dev = dev_feat if n_qubits == n_qubits_feat else dev_prot
            qc = create_quantum_circuit(n_qubits, n_layers, dev, measure_first_only)
            self.qlayer = TorchLayer(qc, weight_shapes=weight_shapes)
            if generator is not None:
                with torch.no_grad():
                    self.qlayer.weights.data = torch.randn((n_qubits, n_layers, 4), generator=generator) * 0.1
        else:
            self.qlayer = TorchLayer(build_qcnn_circuit, weight_shapes={"params": (56,)})
            if generator is not None:
                with torch.no_grad():
                    self.qlayer.params.data = torch.randn((56,), generator=generator) * 0.1

    def forward(self, x):
        return self.qlayer(x)


class HQNN(nn.Module):
    def __init__(self, n_quantum_layers=14):
        super(HQNN, self).__init__()

        self.embed_seq = nn.Embedding(65+1, 32)
        self.embed_ss = nn.Embedding(75+1, 32)
        self.embed_two = nn.Embedding(7+1, 32)
        self.pep_fc = nn.Linear(3, 32)
        self.prot_fc = nn.Linear(23, 32)

        self.quantum_feat = QuantumLayer(n_qubits_feat, n_layers=n_quantum_layers, measure_first_only=False)
        self.quantum_prot = QuantumLayer(n_qubits_prot, n_layers=n_quantum_layers, measure_first_only=False)
        self.quantum_qcnn = QuantumLayer(n_qubits_qcnn, n_layers=10)

        self.global_max_pooling = GlobalMaxPool1d()
        self.output_linear = nn.Linear(1, 1)

        print('HQNN')   

    def forward(self, x_pep, x_prot, x_pep_ss, x_prot_ss, x_pep_2, x_prot_2, x_pep_dense, x_prot_dense):
        pep_seq_emb = self.embed_seq(x_pep.long())
        pep_ss_emb = self.embed_ss(x_pep_ss.long())
        pep_2_emb = self.embed_two(x_pep_2.long())
        pep_dense = self.pep_fc(x_pep_dense)
        encode_peptide = torch.cat([pep_seq_emb, pep_ss_emb, pep_2_emb, pep_dense], dim=-1)
        encode_peptide = encode_peptide.permute(0, 2, 1)

        batch_size, num_channels, seq_len = encode_peptide.shape
        feat_input_pep = encode_peptide[:, :, :32].reshape(batch_size * num_channels, 32)
        feat_quant_pep = self.quantum_feat(feat_input_pep)
        feat_quant_pep = feat_quant_pep.reshape(batch_size, num_channels, 5)
        feat_quant_pep = feat_quant_pep.permute(0, 2, 1)
        pooled_pep = self.global_max_pooling(feat_quant_pep)

        prot_seq_emb = self.embed_seq(x_prot.long())
        prot_ss_emb = self.embed_ss(x_prot_ss.long())
        prot_2_emb = self.embed_two(x_prot_2.long())
        prot_dense = self.prot_fc(x_prot_dense)
        encode_protein = torch.cat([prot_seq_emb, prot_ss_emb, prot_2_emb, prot_dense], dim=-1)
        encode_protein = encode_protein.permute(0, 2, 1)
        feat_input_prot = encode_protein[:, :, :512].reshape(batch_size * num_channels, 512)
        feat_quant_prot = self.quantum_prot(feat_input_prot)
        feat_quant_prot = feat_quant_prot.reshape(batch_size, num_channels, 9)
        feat_quant_prot = feat_quant_prot.permute(0, 2, 1)
        pooled_prot = self.global_max_pooling(feat_quant_prot)

        pooled = torch.cat([pooled_pep, pooled_prot], dim=1)
        output = self.quantum_qcnn(pooled)
        predictions = self.output_linear(output.unsqueeze(-1)).squeeze(-1)
        return predictions


if __name__ == "__main__":
    model = HQNN(n_quantum_layers=14)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,} ({total_params / 1000:.3f} K)")
