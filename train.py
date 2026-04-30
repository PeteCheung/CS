from torch import no_grad
from torch.utils.data import DataLoader
from torch import optim, tensor
from losses import regression_loss, digitclassifier_loss, languageid_loss, digitconvolution_Loss
from torch import movedim




def train_perceptron(model, dataset):
    """
    Train the perceptron until convergence.
    You can iterate through DataLoader in order to 
    retrieve all the batches you need to train on.

    Each sample in the dataloader is in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.
    """
    with no_grad():
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        conv = False
        while not conv:
            conv = True
            for b in dataloader:
                x = b['x']
                y = b['label']
                pred = model.get_prediction(x)
                if pred != y.item():
                    conv = False
                    xshape = x.view(1,-1)
                    model.w += xshape*y


def train_regression(model, dataset):
    """
    Trains the model.

    In order to create batches, create a DataLoader object and pass in `dataset` as well as your required 
    batch size. You can look at PerceptronModel as a guideline for how you should implement the DataLoader

    Each sample in the dataloader object will be in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.

    Inputs:
        model: Pytorch model to use
        dataset: a PyTorch dataset object containing data to be trained on
        
    """
    model.train()
    dl = DataLoader(dataset, batch_size=64, shuffle=True)
    lr = 0.001
    opt = optim.Adam(model.parameters(), lr=lr)
    max_epochs = 1000
    for _ in range(max_epochs):
        tot = 0.0
        n = 0
        for b in dl:
            x = b['x']
            y = b['label']
            opt.zero_grad()
            ypred = model(x)
            loss = regression_loss(ypred,y)
            loss.backward()
            opt.step()
            tot += loss.item()
            n+=1
        if n>0 and tot/n <=0.01:
            break


def train_digitclassifier(model, dataset):
    """
    Trains the model.
    """
    model.train()
    dl = DataLoader(dataset, batch_size=64, shuffle=True)
    lr = 0.001
    opt = optim.Adam(model.parameters(), lr=lr)
    max_epochs = 20
    for _ in range(max_epochs):
        for b in dl:
            x = b['x']
            y = b['label']
            opt.zero_grad()
            y_pred = model(x)
            loss = digitclassifier_loss(y_pred, y)
            loss.backward()
            opt.step()



def train_languageid(model, dataset):
    """
    Trains the model.

    Note that when you iterate through dataloader, each batch will returned as its own vector in the form
    (batch_size x length of word x self.num_chars). However, in order to run multiple samples at the same time,
    get_loss() and run() expect each batch to be in the form (length of word x batch_size x self.num_chars), meaning
    that you need to switch the first two dimensions of every batch. This can be done with the movedim() function 
    as follows:

    movedim(input_vector, initial_dimension_position, final_dimension_position)

    For more information, look at the pytorch documentation of torch.movedim()
    """
    model.train()
    dl = DataLoader(dataset, batch_size=64, shuffle=True)
    lr = 0.001
    opt = optim.Adam(model.parameters(), lr=lr)
    max_epochs = 30
    for _ in range(max_epochs):
        for b in dl:
            x = b['x']
            y = b['label']
            x = movedim(x, 1, 0)
            xs = [x[i] for i in range(x.shape[0])]
            opt.zero_grad()
            y_pred = model(xs)
            loss = languageid_loss(y_pred, y)
            loss.backward()
            opt.step()



def Train_DigitConvolution(model, dataset):
    """
    Trains the model.
    """
    model.train()
    dl = DataLoader(dataset, batch_size=64, shuffle=True)
    lr = 0.001
    opt = optim.Adam(model.parameters(), lr=lr)
    max_epochs = 10
    for _ in range(max_epochs):
        for b in dl:
            x = b['x']
            y = b['label']
            opt.zero_grad()
            y_pred = model(x)
            loss = digitconvolution_Loss(y_pred, y)
            loss.backward()
            opt.step()
