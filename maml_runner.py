import time
import copy
import numpy as np
import torch
from collections import OrderedDict
from maml import Maml
from maml_logger import Maml_Logger
from torch.utils.tensorboard import SummaryWriter


class Maml_Runner:

    def __init__(self, 
                 model, 
                 gradient_steps=5,
                 test_gradient_steps=10,
                 lr=0.01, 
                 meta_lr=0.001,
                 log_dir="runs/maml",
                 experiment_name="default"):
        
        self.maml = Maml(model, 
                     gradient_steps=gradient_steps,
                     test_gradient_steps=test_gradient_steps,
                     lr=lr, 
                     meta_lr=meta_lr)
        self.logger = Maml_Logger(log_dir, experiment_name)
        self.experiment_name = experiment_name
        
        # Istruzioni per visualizzare TensorBoard
        print(f"\nPer visualizzare i progressi in tempo reale durante l'addestramento:")
        print(f"1. Aprire un terminale")
        print(f"2. Eseguire: tensorboard --logdir={log_dir}")
        print(f"3. Aprire: http://localhost:6006")
        print(f"I dati saranno aggiornati in tempo reale durante l'addestramento.\n")

    def train(self, train_dataloader, val_dataloader, n_epochs=400, val_freq=10):
        """
        addestra il modello 
        """
        best_val_acc = 0.0
        best_model = None
        
        print(f"\n{'='*50}")
        print(f"INIZIO TRAINING ESPERIMENTO: {self.experiment_name}")
        print(f"{'='*50}")
        print(f"Parametri: lr={self.maml.lr}, meta_lr={self.maml.meta_lr}, gradient_steps={self.maml.gradient_steps}")
        print(f"Epoche totali: {n_epochs}")
        print(f"{'='*50}\n")
        
        start_time = time.time()
        
        for epoch in range(1, n_epochs+1):
            
            torch.cuda.empty_cache()
            epoch_losses = []
            epoch_accs = []
            self.maml.model.train()

            #si scorrono tutti i batch di train
            for batch_idx, batch in enumerate(train_dataloader):
                # Si calcolano loss e accuracy
                train_loss, train_acc = self.maml.meta_forward(batch)
                epoch_losses.append(train_loss)
                epoch_accs.append(train_acc)
                
                #logging più frequente per visualizzare progressi in tempo reale
                global_step = (epoch-1) * len(train_dataloader) + batch_idx
                
                #log di ogni batch per visualizzazione in tempo reale
                self.logger.log_training(train_loss, train_acc, global_step)
                
                #aggiorna la barra di progresso ogni 10 batch
                if batch_idx % 10 == 0:
                    elapsed = time.time() - start_time
                    print(f"Epoca {epoch}, Batch {batch_idx}/{len(train_dataloader)}: "
                          f"Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, "
                          f"Tempo: {elapsed:.2f}s", end="\r")
            
            #calcola medie dell'epoca
            train_loss = np.mean(epoch_losses)
            train_accuracy = np.mean(epoch_accs)
            
            #log delle medie dell'epoca
            epoch_step = epoch * len(train_dataloader)
            self.logger.log_training(train_loss, train_accuracy, epoch_step)
            
            #validazione periodica
            if epoch % val_freq == 0:
                print(f"\nValidazione in corso per l'epoca {epoch}...")
                val_losses = []
                val_accuracies = []

                #si scorrono tutti i batch di validazione
                for val_batch_idx, val_batch in enumerate(val_dataloader):
                    
                    #si calcolano la loss e l'accuracy
                    batch_val_loss, batch_val_accuracy = self.maml.validation_step(val_batch)
                    val_losses.append(batch_val_loss)
                    val_accuracies.append(batch_val_accuracy)
                    
                    #log di ogni batch per visualizzazione in tempo reale
                    val_global_step = epoch_step + val_batch_idx
                    self.logger.log_validation(batch_val_loss, batch_val_accuracy, val_global_step)

                #si calcolano le medie
                val_loss = np.mean(val_losses)
                val_accuracy = np.mean(val_accuracies)
                
                #log delle medie della validazione
                self.logger.log_validation(val_loss, val_accuracy, epoch_step)
                
                print(f"Epoca {epoch} - Validazione: Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.4f}")
                print(f"Accuracy corrente: {val_accuracy:.4f}, Best: {best_val_acc:.4f}")
                
                #salva il modello migliore (utilizzando state_dict invece di copy.deepcopy)
                if val_accuracy > best_val_acc:
                    best_val_acc = val_accuracy
                    best_model = OrderedDict((name, param.clone()) for name, param in self.maml.model.named_parameters())
                    print(f"Nuovo miglior modello salvato! Accuracy: {best_val_acc:.4f}")
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= 10:
                    break

            #stampa dei progressi
            elapsed = time.time() - start_time
            print(
                f"Epoca {epoch}/{n_epochs}: Train Loss: {train_loss:.4f}, "
                f"Train Accuracy: {train_accuracy:.4f}, Tempo: {elapsed:.2f}s"
            )
        
        #si carica il modello migliore (se disponibile)
        if best_model is not None:
            #carica i parametri del miglior modello
            with torch.no_grad():
                for (name, param), best_param in zip(self.maml.model.named_parameters(), best_model.values()):
                    param.copy_(best_param)
            print(f"\nTraining completato!")
            print(f"Caricato il miglior modello con accuratezza di validazione: {best_val_acc:.4f}")
        
        #log degli iperparametri finali
        self.logger.log_hyperparams(
            {
                'lr': self.maml.lr,
                'meta_lr': self.maml.meta_lr,
                'gradient_steps': self.maml.gradient_steps,
                'experiment': self.experiment_name
            },
            {
                'hparam/best_val_accuracy': best_val_acc,
                'hparam/final_train_loss': train_loss,
                'hparam/final_train_accuracy': train_accuracy
            }
        )
        
        return self.maml.model
    
    def test(self, test_dataloader, n_test_tasks=600, save_path=None):
        """
        testa il modello
        """
        test_accuracies = []
        test_losses = []
        
        print(f"\n{'='*50}")
        print(f"INIZIO TEST ESPERIMENTO: {self.experiment_name}")
        print(f"Numero task di test: {n_test_tasks}")
        print(f"{'='*50}\n")
        
        #conta quanti task sono già stati processati
        processed_tasks = 0
        start_time = time.time()
        
        #continua fino a quando non sono stati testati abbastanza task
        while processed_tasks < n_test_tasks:
            # Si ottiene un batch dal dataloader
            for batch_idx, batch in enumerate(test_dataloader):
                if processed_tasks >= n_test_tasks:
                    break
                
                #si processano i batch
                batch_loss, batch_accuracy = self.maml.validation_step(batch, "test")
                
                #logging in tempo reale
                self.logger.log_test(batch_loss, batch_accuracy, processed_tasks)
                
                test_losses.append(batch_loss)
                test_accuracies.append(batch_accuracy)
                
                processed_tasks += 1
                
                #aggiorna la barra di progresso
                if processed_tasks % 10 == 0:
                    elapsed = time.time() - start_time
                    mean_acc_so_far = np.mean(test_accuracies)
                    print(f"Test task {processed_tasks}/{n_test_tasks}: "
                          f"Loss corrente: {batch_loss:.4f}, Acc corrente: {batch_accuracy:.4f}, "
                          f"Acc media: {mean_acc_so_far:.4f}, Tempo: {elapsed:.2f}s", end="\r")
                
                #aggiorna i grafici ogni 50 task
                if processed_tasks % 50 == 0:
                    current_mean = np.mean(test_accuracies)
                    current_std = np.std(test_accuracies)
                    current_conf = 1.96 * current_std / np.sqrt(len(test_accuracies))
                    print(f"\nProgresso test ({processed_tasks}/{n_test_tasks}): "
                          f"Acc media: {current_mean:.4f}, "
                          f"CI: [{current_mean - current_conf:.4f}, {current_mean + current_conf:.4f}]")
        
        #si calcolano le statistiche finali
        mean_accuracy = np.mean(test_accuracies)
        std_accuracy = np.std(test_accuracies)
        conf_interval = 1.96 * std_accuracy / np.sqrt(len(test_accuracies))
        
        print(f"\n{'='*50}")
        print(f"TEST COMPLETATO PER: {self.experiment_name}")
        print(f"{'='*50}")
        print(f"Accuracy media: {mean_accuracy:.4f}")
        print(f"Deviazione standard: {std_accuracy:.4f}")
        print(f"Intervallo di confidenza al 95%: [{mean_accuracy - conf_interval:.4f}, {mean_accuracy + conf_interval:.4f}]")
        print(f"{'='*50}\n")
        
        #salva risultati
        if save_path:
            result_dict = {
                'mean_accuracy': mean_accuracy,
                'std_accuracy': std_accuracy,
                'conf_interval': conf_interval,
                'test_accuracies': test_accuracies,
                'test_losses': test_losses
            }
            torch.save(result_dict, save_path)
            print(f"Risultati salvati in: {save_path}")
            
            #aggiunge i risultati finali anche in TensorBoard
            self.logger.writer.add_text(
                f"{self.experiment_name}/Test_Results",
                f"Mean Accuracy: {mean_accuracy:.4f}\n"
                f"Std Deviation: {std_accuracy:.4f}\n"
                f"95% CI: [{mean_accuracy - conf_interval:.4f}, {mean_accuracy + conf_interval:.4f}]",
                0
            )
        
        #chiude il logger
        self.logger.close()
        
        return mean_accuracy, (mean_accuracy - conf_interval, mean_accuracy + conf_interval)
