import torch.nn as nn

class Autoencoder(nn.Module):
    """AutoEncoder module that projects features to latent space."""

    def __init__(self, input_dim, feature_dim, classnum, activation='relu', batchnorm=True):
        super(Autoencoder, self).__init__()
        self._activation = activation
        self._batchnorm = batchnorm

        # Encoder definition
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(512, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, feature_dim),
        )

        # Decoder definition
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(512, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, input_dim)
        )

    def forward(self, x):

        z = self.encoder(x)
        xr = self.decoder(z)

        return z, xr

