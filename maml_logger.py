from torch.utils.tensorboard import SummaryWriter

class Maml_Logger:

    """
    classe responsabile del logging durante l'addestramento MAML
    """
    
    def __init__(self, log_dir="runs/maml", 
                 experiment_name="default"):
        
        self.experiment_name = experiment_name
        self.writer = SummaryWriter(log_dir)
        print(f"TensorBoard logs saranno salvati in: {log_dir}")
        
        #liste per salvare i risultati
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.test_losses = []
        self.test_accuracies = []
    
    def log_training(self, loss, accuracy, global_step):
        """
        registra metriche di training
        """
        self.train_losses.append(loss)
        self.train_accuracies.append(accuracy)
        self.writer.add_scalars(
            f'{self.experiment_name}/Loss', 
            {'train': loss}, 
            global_step
        )
        self.writer.add_scalars(
            f'{self.experiment_name}/Accuracy', 
            {'train': accuracy}, 
            global_step
        )
    
    def log_validation(self, loss, accuracy, global_step):
        """
        registra metriche di validazione
        """
        self.val_losses.append(loss)
        self.val_accuracies.append(accuracy)
        self.writer.add_scalars(
            f'{self.experiment_name}/Loss', 
            {'val': loss}, 
            global_step
        )
        self.writer.add_scalars(
            f'{self.experiment_name}/Accuracy', 
            {'val': accuracy}, 
            global_step
        )
    
    def log_test(self, loss, accuracy, step):
        """
        registra metriche di test
        """
        self.test_losses.append(loss)
        self.test_accuracies.append(accuracy)
        self.writer.add_scalars(
            f'{self.experiment_name}/Loss', 
            {'test': loss}, 
            step
        )
        self.writer.add_scalars(
            f'{self.experiment_name}/Accuracy', 
            {'test': accuracy}, 
            step
        )
    
    def log_hyperparams(self, hparams, metrics):
        """
        registra gli iperparametri
        """
        self.writer.add_hparams(hparams, metrics)
    
    def close(self):
        """
        chiude il writer
        """
        self.writer.close()