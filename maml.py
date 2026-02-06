import torch
import torch.nn as nn
from torch import autograd
from torch.nn.modules import loss
import copy
import numpy as np
from collections import OrderedDict
from torch.func import functional_call

class Maml(nn.Module):

    """
    classe che riproduce la tecnica Model Agnostic Meta Learning
    descritta in Finn et al. 2017    
    """
    
    def __init__(self, 
                 model, 
                 gradient_steps=5,
                 test_gradient_steps=10,
                 lr=0.01, 
                 meta_lr=0.001):

        super().__init__()

        self.model = model                                                    #modello su cui si applica MAML
        self.device = "cuda" if torch.cuda.is_available() else "cpu"          #si rende disponibile l'utilizzo della GPU
        model.to(self.device)                                                 #si sposta il modello sul device disponibile
        self.lr = lr                                                          #learning rate dell'adattamento interno - alpha in Finn et al. 2017
        self.meta_lr = meta_lr                                                #learning rate dell'adattamente esterno - beta in Finn et al. 2017
        self.gradient_steps = gradient_steps                                  #numero di step di gradienti dell'adattamento interno in fase di training
        self.test_gradient_steps = test_gradient_steps                        #numero di step di gradienti dell'adattamento interno in fase di testing
        self.loss_fn = nn.CrossEntropyLoss()                                  #funzione di loss scelta in  Finn et al. 2017
        self.meta_optimizer = torch.optim.Adam(                               #ottimizzatore per l'adattamento esterno
            self.model.parameters(), 
            lr=self.meta_lr,
            weight_decay=0.0001
        )

    def functional_forward(self, x, params=None):
        """
        esegue una forward pass utilizzando i parametri forniti invece di quelli del modello
        """

        #se non passiamo parametri esegue un forward normale
        if params is None:
            return self.model(x)

        return functional_call(self.model, params, (x,))                    

    def forward(self, 
                support_images, 
                support_labels, 
                mode="train"):

        """
        ciclo interno di MAML
        """
        
        #si copiano i parametri del modello per effettuare l'adattamento interno,
        #lasciando inalterati i parametri iniziali.
        #ciò servirà poi a calcolare i gradienti della loss
        #sui parametri adattati rispetto ai parametri originali.
        adapted_state_dict = OrderedDict(
            (name, param) 
            for name, param in self.model.named_parameters()
        )

        #a seconda della modalità eseguiamo un numero diverso di discesa del gradiente
        for step in range(self.test_gradient_steps if mode == "test" else self.gradient_steps):
            #forward pass con i parametri adattati
            support_logits = self.functional_forward(support_images, adapted_state_dict)
            inner_loss = self.loss_fn(support_logits, support_labels)
            
            #calcoliamo i gradienti rispetto ai parametri adattati,
            #utilizziamo autograd.grad con l'opzione create_graph=True
            #in fase di train, cioè quando abbiamo bisogno di mantenere
            #il grafo per calcolare le derivate di ordine superiore.
            #ciò ci permetterà, col .backward() nel ciclo esterno,
            #di sfruttare la derivazione automatica per non calcolare
            #la matrice hessiana H ma solo la derivata direzionale Hv (nabla(nablaf dot v))
            #ciò riduce il costo computazionale di questa operazione da O(n^2) a O(n) 
            grads = torch.autograd.grad(
                inner_loss,
                adapted_state_dict.values(),
                create_graph=(mode == "train"),
                allow_unused=True
            )
            
            #aggiorniamo i parametri adattati
            adapted_state_dict = OrderedDict(
                (name, param - self.lr * (grad if grad is not None else torch.zeros_like(param)))
                for (name, param), grad in zip(adapted_state_dict.items(), grads)
            )
    
        return adapted_state_dict


    def meta_forward(self, batch):
        """
        ciclo esterno
        """
        self.model.train()
    
        #inizializzazione liste per calcolare le loss e l'accuracy finali
        meta_losses = []
        meta_accuracies = []
    
        #per ogni task nel batch 
        for task in batch:
            #si estraggono i dati relativi al support set e al query set
            support_images = task["support_images"].to(self.device)
            support_labels = task["support_labels"].to(self.device)
            query_images = task["query_images"].to(self.device)
            query_labels = task["query_labels"].to(self.device)
    
            #adattamento dei parametri 
            adapted_params = self.forward(support_images, support_labels)

            #calcolo della loss sul query set usando i parametri adattati
            query_logits = self.functional_forward(query_images, adapted_params)
            query_loss = self.loss_fn(query_logits, query_labels)
            meta_losses.append(query_loss)

            #calcolo dell'accuracy sul query set
            with torch.no_grad():
                _, predicted = torch.max(query_logits.data, 1)
                correct = (predicted == query_labels).sum().item()
                total = query_labels.size(0)
                task_accuracy = correct / total
                
            meta_accuracies.append(task_accuracy)
    
        #loss media sui task del batch
        total_meta_loss = torch.stack(meta_losses).mean()
        total_meta_accuracy = np.mean(meta_accuracies)
        
        self.meta_optimizer.zero_grad()
        total_meta_loss.backward()
        
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.meta_optimizer.step()
    
        return total_meta_loss.item(), total_meta_accuracy


    def validation_step(self, batch, mode="eval"):
        """
        esegue la validazione su un batch di task
        """
        self.model.eval()
        
        meta_losses = []
        meta_accuracies = []
        
        for task in batch:
            #prepara i dati
            support_images = task["support_images"].to(self.device)
            support_labels = task["support_labels"].to(self.device)
            query_images = task["query_images"].to(self.device)
            query_labels = task["query_labels"].to(self.device)
            
            #adattamento (ciclo interno)
            adapted_params = self.forward(
                support_images, 
                support_labels, 
                mode=mode
            )
            
            #valutazione sul query set
            with torch.no_grad():
                query_logits = self.functional_forward(query_images, adapted_params)
                loss = self.loss_fn(query_logits, query_labels)
                
                _, predicted = torch.max(query_logits.data, 1)
                correct = (predicted == query_labels).sum().item()
                total = query_labels.size(0)
                accuracy = correct / total
            
            meta_losses.append(loss.item())
            meta_accuracies.append(accuracy)

        return np.mean(meta_losses), np.mean(meta_accuracies)
