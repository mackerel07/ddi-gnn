import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D, SimilarityMaps
import matplotlib.pyplot as plt
import numpy as np
from io import BytesIO
from PIL import Image

# 1. 분자 그래프 변환 엔진
def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return None
    atom_features = []
    for atom in mol.GetAtoms():
        features = [
            float(atom.GetAtomicNum()), float(atom.GetDegree()),
            float(atom.GetFormalCharge()), float(atom.GetTotalNumHs()),
            float(atom.IsInRing()), float(atom.GetIsAromatic())
        ]
        atom_features.append(features)
    x = torch.tensor(atom_features, dtype=torch.float)
    edge_indices = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_indices.append([i, j]); edge_indices.append([j, i])
    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    return Data(x=x, edge_index=edge_index), mol

# 2. GAT 모델 (안정화 버전)
class GATPredictor(nn.Module):
    def __init__(self):
        super(GATPredictor, self).__init__()
        self.conv1 = GATConv(6, 32, heads=4, concat=True) 
        self.conv2 = GATConv(32 * 4, 64, heads=4, concat=True)
        self.conv3 = GATConv(64 * 4, 128, heads=1, concat=False)
        self.fc1 = nn.Linear(128 * 2, 64)
        self.fc2 = nn.Linear(64, 1)

    def encode_molecule(self, data, return_importance=False):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.elu(self.conv1(x, edge_index))
        x = F.elu(self.conv2(x, edge_index))
        x = self.conv3(x, edge_index)
        
        importance = torch.norm(x, dim=1).detach().cpu().numpy()
        pooled = global_mean_pool(x, batch)
        
        if return_importance: return pooled, importance
        return pooled

    def forward(self, drug_a, drug_b):
        vec_a = self.encode_molecule(drug_a)
        vec_b = self.encode_molecule(drug_b)
        combined = torch.cat([vec_a, vec_b], dim=1)
        out = F.relu(self.fc1(combined))
        return torch.sigmoid(self.fc2(out))

# 3. 데이터셋 설정
DRUG_SMILES = {
    "Warfarin": "C1=CC=C(C=C1)C(C2=C(C(=O)OC3=CC=CC=C32)O)CC(=O)C",
    "Amiodarone": "CCCCN(CCCC)CCOC1=C(C=C(C=C1)C2=C(OC3=CC=CC=C32)C(=O)C4=CC(=I)C(C(=I)C4)O)",
    "Dronedarone": "CCCCN(CCCC)CCOC1=C(C=C(C=C1)C2=C(OC3=CC=CC=C32)NS(=O)(=O)C)C(=O)CCCC",
    "Simvastatin": "CCC(C)C(=O)OC1CC(C=C2C1C(C(C=C2)C)CCC3CC(CC(=O)O3)O)C",
    "Clarithromycin": "CCC1C(C(C(C(=O)C(CC(C(C(C(C(C(=O)O1)C)OC2CC(C(C(O2)C)O)(C)OC)C)OC3C(C(CC(O3)C)N(C)C)O)(C)OC)C)C)O)(C)O",
    "Atorvastatin": "CC(C)C1=C(C(=C(N1CCC(O)CC(O)CC(=O)O)C2=CC=C(C=C2)F)C3=CC=CC=C3)C(=O)NC4=CC=CC=C4",
    "Erythromycin": "CCC1OC(=O)C(C)C(OC2CC(C)(OC)C(O)C(C)O2)C(C)C(OC3OC(C)CC(C3O)N(C)C)C(C)(O)CC(C)C(O)C(C)C(=O)C1C",
    "Metformin": "CN(C)C(=N)N=C(N)N"
}

training_pairs = [
    ("Warfarin", "Amiodarone", 1.0), ("Simvastatin", "Clarithromycin", 1.0),
    ("Warfarin", "Dronedarone", 0.3), ("Simvastatin", "Warfarin", 0.0), ("Warfarin", "Metformin", 0.0)
]

# 모델 학습
model = GATPredictor()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

print("--- AI가 약물 상호작용 패턴을 학습 중입니다 (300 Epochs) ---")
for epoch in range(300):
    model.train()
    for d1_name, d2_name, label in training_pairs:
        g1, _ = smiles_to_graph(DRUG_SMILES[d1_name])
        g2, _ = smiles_to_graph(DRUG_SMILES[d2_name])
        g1.batch, g2.batch = torch.zeros(g1.x.shape[0], dtype=torch.long), torch.zeros(g2.x.shape[0], dtype=torch.long)
        optimizer.zero_grad(); pred = model(g1, g2)
        loss = criterion(pred, torch.tensor([[label]], dtype=torch.float))
        loss.backward(); optimizer.step()
print("--- 학습 완료 ---\n")

# 4. 고가시성 시각화 및 실행 엔진
def get_clean_attention_map(mol, weights, size=(600, 600)):
    weights = np.array(weights)
    weights = (weights - np.min(weights)) / (np.max(weights) - np.min(weights) + 1e-6)
    weights = np.where(weights > 0.7, weights**2, 0)
    d2d = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    SimilarityMaps.GetSimilarityMapFromWeights(mol, weights.tolist(), draw2d=d2d, colorMap='Reds', contourLines=0)
    d2d.FinishDrawing()
    return Image.open(BytesIO(d2d.GetDrawingText()))

def visualize_final(d1_name, d2_name):
    model.eval()
    res1 = smiles_to_graph(DRUG_SMILES[d1_name])
    res2 = smiles_to_graph(DRUG_SMILES[d2_name])
    g1, mol1 = res1; g2, mol2 = res2
    g1.batch, g2.batch = torch.zeros(g1.x.shape[0], dtype=torch.long), torch.zeros(g2.x.shape[0], dtype=torch.long)
    
    with torch.no_grad():
        score = model(g1, g2).item()
        _, imp1 = model.encode_molecule(g1, return_importance=True)
        _, imp2 = model.encode_molecule(g2, return_importance=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), facecolor='white')
    fig.suptitle(f"DDI Prediction Result (Risk Score: {score:.2f})", fontsize=22, fontweight='bold')
    ax1.imshow(get_clean_attention_map(mol1, imp1.tolist()))
    ax1.set_title(f"Target: {d1_name}", fontsize=15); ax1.axis('off')
    ax2.imshow(get_clean_attention_map(mol2, imp2.tolist()))
    ax2.set_title(f"Inhibitor: {d2_name}", fontsize=15); ax2.axis('off')
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
# 5. 사용자 입력 루프 (Execution)
# ---------------------------------------------------------
def start_interactive_session():
    print("====================================================")
    print("      GNN 약물 상호작용(DDI) 실시간 분석 시스템")
    print("====================================================")
    print("분석 가능 약물 리스트:")
    print(", ".join(DRUG_SMILES.keys()))
    print("----------------------------------------------------")
    print("(종료하려면 'q'를 입력하세요)")

    while True:
        drug1 = input("\n첫 번째 약물을 입력하세요: ").strip()
        if drug1.lower() == 'q': break
        
        drug2 = input("두 번째 약물을 입력하세요: ").strip()
        if drug2.lower() == 'q': break

        if drug1 in DRUG_SMILES and drug2 in DRUG_SMILES:
            print(f"[*] {drug1}와 {drug2}의 분자 구조를 분석 중...")
            visualize_final(drug1, drug2)
        else:
            print("[!] 오류: 리스트에 있는 약물 이름을 정확히 입력해주세요.")
            print(f"목록: {', '.join(DRUG_SMILES.keys())}")

if __name__ == "__main__":
    start_interactive_session()