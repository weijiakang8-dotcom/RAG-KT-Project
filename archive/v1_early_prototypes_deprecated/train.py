import numpy as np
import torch
from sklearn.metrics import mean_squared_error, roc_auc_score


def train_model(model, train_loader, optimizer, criterion, epochs, use_rag=True):
    """
    Trains the RAG-DKT model.
    If use_rag is True, incorporates the BM25 retrieved vectors.
    If use_rag is False, simulates an Ablation Study by zeroing out the RAG vectors.
    """
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0.0
        
        for batch in train_loader:
            interactions, retrieved_knowledge, labels = batch
            
            # Ablation Study Logic: Remove RAG context if testing baseline
            if not use_rag:
                retrieved_knowledge = torch.zeros_like(retrieved_knowledge)
            
            # 1. Zero the gradients
            optimizer.zero_grad()
            
            # 2. Forward pass (let the model predict)
            predictions = model(interactions, retrieved_knowledge)
            
            # Flatten predictions and labels for loss calculation
            predictions = predictions.view(-1)
            labels = labels.view(-1)
            
            # 3. Calculate Loss (Binary Cross Entropy)
            loss = criterion(predictions, labels)
            
            # 4. Backward pass and Optimization (learn from mistakes)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f}")
        
    return model

def evaluate_model(model, test_loader, use_rag=True):
    """
    Evaluates the model using standard Knowledge Tracing metrics: AUC and RMSE.
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            interactions, retrieved_knowledge, labels = batch
            
            if not use_rag:
                retrieved_knowledge = torch.zeros_like(retrieved_knowledge)
                
            predictions = model(interactions, retrieved_knowledge)
            
            all_preds.extend(predictions.view(-1).cpu().numpy())
            all_labels.extend(labels.view(-1).cpu().numpy())
            
    # Calculate Metrics
    auc = roc_auc_score(all_labels, all_preds)
    rmse = np.sqrt(mean_squared_error(all_labels, all_preds))
    
    print(f"Evaluation Results -> AUC: {auc:.4f} | RMSE: {rmse:.4f}")
    return auc, rmse