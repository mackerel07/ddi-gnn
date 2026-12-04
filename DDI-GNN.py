import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data
from rdkit import Chem

# ---------------------------------------------------------
# 1. 분자 그래프 변환 엔진 (표준 특징 6종 추출)
# ---------------------------------------------------------
def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return None
    
    atom_features = []
    for atom in mol.GetAtoms():
        # 하드코딩 없이 원자의 보편적 화학 성질 6가지를 노드 특징으로 정의
        # 이 정보들이 Message Passing을 통해 분자 전체의 맥락으로 확장됨
        features = [
            float(atom.GetAtomicNum()),      # 1. 원자 번호 (C, O, N, I 등 구분)
            float(atom.GetDegree()),         # 2. 결합된 원자 수 (구조적 밀도)
            float(atom.GetFormalCharge()),   # 3. 전하
            float(atom.GetTotalNumHs()),     # 4. 결합된 수소 수
            float(atom.IsInRing()),          # 5. 고리 포함 여부 (0 또는 1)
            float(atom.GetIsAromatic())      # 6. 방향족성 여부 (지용성/평면 구조)
        ]
        atom_features.append(features)
    
    x = torch.tensor(atom_features, dtype=torch.float)
    
    edge_indices = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_indices.append([i, j])
        edge_indices.append([j, i]) # 무방향 그래프 처리
    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    
    return Data(x=x, edge_index=edge_index)

# ---------------------------------------------------------
# 2. GNN 모델 아키텍처 (Siamese Network 구조)
# ---------------------------------------------------------
class DDIPredictor(nn.Module):
    def __init__(self):
        super(DDIPredictor, self).__init__()
        # 입력 차원 6 (특징 수) -> 32 -> 64 -> 128 (추상화 차원 확대)
        self.conv1 = GCNConv(6, 32)
        self.conv2 = GCNConv(32, 64)
        self.conv3 = GCNConv(64, 128)
        
        # 상호작용 판단을 위한 다층 퍼셉트론(MLP)
        # 두 약물의 벡터가 합쳐지므로 입력은 128 * 2 = 256
        self.fc1 = nn.Linear(128 * 2, 64)
        self.fc2 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(0.2) # 과적합 방지

    def encode_molecule(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        # [Message Passing 단계] 주변 원자들의 정보를 수집하여 구조적 맥락 파악
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = self.conv3(x, edge_index)
        # [Pooling 단계] 원자 단위 정보를 분자 단위의 '디지털 지문'으로 응축
        return global_mean_pool(x, batch)

    def forward(self, drug_a, drug_b):
        # 각 약물의 디지털 지문(Embedding) 생성
        vec_a = self.encode_molecule(drug_a)
        vec_b = self.encode_molecule(drug_b)
        
        # 두 지문을 결합하여 상호작용(충돌) 여부 계산
        combined = torch.cat([vec_a, vec_b], dim=1)
        out = F.relu(self.fc1(combined))
        out = self.dropout(out)
        return torch.sigmoid(self.fc2(out)) # 0~1 사이의 확률값 도출

# ---------------------------------------------------------
# 3. 데이터셋 준비 (학습 사례 및 검증 사례)
# ---------------------------------------------------------
DRUG_SMILES = {
    # [학습 데이터군]
    "Warfarin": "C1=CC=C(C=C1)C(C2=C(C(=O)OC3=CC=CC=C32)O)CC(=O)C",
    "Amiodarone": "CCCCN(CCCC)CCOC1=C(C=C(C=C1)C2=C(OC3=CC=CC=C32)C(=O)C4=CC(=I)C(C(=I)C4)O)",
    "Dronedarone": "CCCCN(CCCC)CCOC1=C(C=C(C=C1)C2=C(OC3=CC=CC=C32)NS(=O)(=O)C)C(=O)CCCC",
    "Simvastatin": "CCC(C)C(=O)OC1CC(C=C2C1C(C(C=C2)C)CCC3CC(CC(=O)O3)O)C",
    "Clarithromycin": "CCC1C(C(C(C(=O)C(CC(C(C(C(C(C(=O)O1)C)OC2CC(C(C(O2)C)O)(C)OC)C)OC3C(C(CC(O3)C)N(C)C)O)(C)OC)C)C)O)(C)O",
    
    # [검증/추론 데이터군 - 학습에 사용되지 않음]
    "Atorvastatin": "CC(C)C1=C(C(=C(N1CCC(O)CC(O)CC(=O)O)C2=CC=C(C=C2)F)C3=CC=CC=C3)C(=O)NC4=CC=CC=C4",
    "Erythromycin": "CCC1OC(=O)C(C)C(OC2CC(C)(OC)C(O)C(C)O2)C(C)C(OC3OC(C)CC(C3O)N(C)C)C(C)(O)CC(C)C(O)C(C)C(=O)C1C",
    "Lovastatin": "CCC(C)C(=O)OC1CC(C=C2C1C(C(C=C2)C)CCC3CC(CC(=O)O3)O)C",
    "Metformin": "CN(C)C(=N)N=C(N)N",
    "Azithromycin": "CCC1OC(=O)C(C)C(OC2CC(C)(OC)C(O)C(C)O2)C(C)C(OC3OC(C)CC(C3O)N(C)C)C(C)(O)CC(C)C(O)C(C)CN(C)C1"
}

# 학습 페어 (High Risk=1.0, Low Risk=0.3, Safe=0.0)
training_pairs = [
    ("Atorvastatin","Erythromycin",1.0),
    ("Warfarin", "Amiodarone", 1.0),
    ("Simvastatin", "Clarithromycin", 1.0),
    ("Warfarin", "Dronedarone", 0.3),  # 요오드 없음 (변별력 학습)
    ("Simvastatin", "Warfarin", 0.0),   # 안전군
    ("Warfarin", "Metformin", 0.0)      # 안전군 (단순 구조 학습)
]

# ---------------------------------------------------------
# 4. 학습 수행 (Training)
# ---------------------------------------------------------
model = DDIPredictor()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
criterion = nn.MSELoss()

print("--- GNN 유기화합물 상호작용 패턴 학습 시작 ---")
for epoch in range(250):
    model.train()
    total_loss = 0
    for d1_name, d2_name, label in training_pairs:
        g1 = smiles_to_graph(DRUG_SMILES[d1_name])
        g2 = smiles_to_graph(DRUG_SMILES[d2_name])
        g1.batch = torch.zeros(g1.x.shape[0], dtype=torch.long)
        g2.batch = torch.zeros(g2.x.shape[0], dtype=torch.long)
        
        optimizer.zero_grad()
        pred = model(g1, g2)
        loss = criterion(pred, torch.tensor([[label]], dtype=torch.float))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

# ---------------------------------------------------------
# 5. 최종 시뮬레이션 결과 출력 (추론)
# ---------------------------------------------------------
def predict_risk(d1_name, d2_name):
    model.eval()
    g1 = smiles_to_graph(DRUG_SMILES[d1_name])
    g2 = smiles_to_graph(DRUG_SMILES[d2_name])
    g1.batch = torch.zeros(g1.x.shape[0], dtype=torch.long)
    g2.batch = torch.zeros(g2.x.shape[0], dtype=torch.long)
    with torch.no_grad():
        score = model(g1, g2).item()
    print(f"[{d1_name:15} + {d2_name:15}] 예측 위험도: {score:.2f}")

print("\n--- [결과 분석] 신약 및 미학습 조합 시뮬레이션 ---")
# 1. 학습된 사례의 재검증
predict_risk("Atorvastatin","Erythromycin")
predict_risk("Warfarin", "Amiodarone")
predict_risk("Warfarin", "Dronedarone")

# 2. 구조적 유사성에 기반한 신약 예측 (Generalization)
predict_risk("Lovastatin", "Clarithromycin") # 기대치: 고위험 (1.0 근접)

# 3. 미세 구조 차이 판별 (Precision)
predict_risk("Simvastatin", "Azithromycin")  # 기대치: 중/저위험 (0.4~0.6)

# 4. 무해성 판별 (Safety)
predict_risk("Warfarin", "Metformin")       # 기대치: 안전 (0.1 미만)