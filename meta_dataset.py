import os
import torch
import random
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils

#si crea un dataset ad hoc per l'utilizzo di MAML su di un mini-ViT
class Meta_Dataset(Dataset):

    def __init__(self, root_dir, mode="val", n_way = 5, k_shot = 1, query_dim = 15, n_task = 100, seed=123):

        random.seed(seed)

        self.root_dir = root_dir                                        #cartella (train, val, test) da cui estrarre le classi che costituiscono i task                             
        self.n_way = n_way                                              #numero delle classi all'interno dei task
        self.k_shot = k_shot                                            #numero di esempi per classe all'interno dei task
        self.n_task = n_task                                            #numero di task che si vuole generare
        self.query_dim = query_dim                                      #numero di immagini per classe su cui vogliamo valutare il task  
        self.classes = os.listdir(root_dir)                             #lista delle classi all'interno della cartella

        #data augmentation ridotta
        if mode == "train":
    
            self.transforms = transforms.Compose([
        #transforms.Resize((84, 84)),
        transforms.Resize((92, 92)),
        transforms.RandomCrop(84),
        transforms.RandomHorizontalFlip(p=0.5),  
        transforms.ColorJitter(                 
            brightness=0.1,                      
            contrast=0.1,                        
            saturation=0.1,                      
            hue=0.05                             
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225]),
    ])
            
            
        else:
            
             self.transforms = transforms.Compose([                          #trasformazioni applicate ai dati
                transforms.Resize([84, 84]),                                     #si ritaglia un immagine di 84x84 come suggerito in Vinyals et al.(2016) e Ravi&Larochelle(2017)
                transforms.ToTensor(),                                           #si trasforma in tensore
                transforms.Normalize(mean = [0.485, 0.456, 0.406],               #si utilizza una normalizzazione batch utilizzando le statistiche globali di ImageNet
                                     std = [0.229, 0.224, 0.225])])

    

    #metodo per ritornare la grandezza del dataset
    def __len__(self):
        return self.n_task
        
    #metodo per estrarre un task dal dataset
    def __getitem__(self, idx):
        #si campionano le classi che comporrano il task
        sampled_class = random.sample(self.classes, self.n_way)

        #si istanziano due coppie di array:

        #liste dei dati su cui verrà adattata la copia del
        #modello nel loop interno di MAML
        support_images, support_labels = [], [] 

        #liste dei dati su cui verrà valutato il modello adattato
        #e su cui calcoleremo la loss nel loop esterno
        #di MAML (e su cui quindi adatteremo il vero modello)
        query_images, query_labels = [], []

        #per ogni classe andiamo a campionare e manipolare
        #le immagini necessarie. si esegue un enumerate 
        #in modo da mappare ogni nome di classe str 
        #in un valore int che servirà al modello
        #per la classificazione
        for label, cls in enumerate(sampled_class):

            #accesso alla cartella campionata
            cls_dir = os.path.join(self.root_dir, cls)
            #estrazione lista delle immagini contenute
            imgs_list = os.listdir(cls_dir)
            #campionamento dei nomi delle immagini di adattamento e valutazione dalla classe campionata
            sampled_imgs = random.sample(imgs_list, self.k_shot + self.query_dim)
            #divisione dei nomi campionati nelle rispettive liste
            support = sampled_imgs[:self.k_shot]
            query = sampled_imgs[self.k_shot:]
                
            #si acquisisce l'immagine dal rispettivo set
            #si applicano poi le trasformazioni necessarie
            #infine si aggiungono l'immagine e l'etichetta
            #alle liste precedentemente istanziate
            for img_name in support:
                img_path = os.path.join(cls_dir, img_name)
                img = Image.open(img_path).convert("RGB")
                img = self.transforms(img)
                support_images.append(img)
                support_labels.append(label)

            for img_name in query:
                img_path = os.path.join(cls_dir, img_name)
                img = Image.open(img_path).convert("RGB")
                img = self.transforms(img)
                query_images.append(img)
                query_labels.append(label)

        #si ritorna un dizionario che contiene immagini ed etichette
        #sia delle immagini di supporto che quelle di query
        return{
                #concateno i tensori delle immagini
                "support_images" : torch.stack(support_images),
                #trasformo le etichette in tensori in modo da renderle compatibili col mini-vit
                "support_labels" : torch.tensor(support_labels),  
                #faccio lo stesso con le immagini e le etichette di query
                "query_images" : torch.stack(query_images),
                "query_labels" : torch.tensor(query_labels)
                }

        #stiamo ritornando un singolo task all'interno del
        #meta-batch che utilizzeremo durante l'apprendimento
           
