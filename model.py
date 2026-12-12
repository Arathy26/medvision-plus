"""Small 2D U-Net. Bundled weights are trained only on generated data."""
from pathlib import Path
import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).with_name("phantom.pt")
torch.set_num_threads(2)


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = block(1, 8)
        self.enc2 = block(8, 16)
        self.bottom = block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(32, 16, 2, 2)
        self.dec2 = block(32, 16)
        self.up1 = nn.ConvTranspose2d(16, 8, 2, 2)
        self.dec1 = block(16, 8)
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        first = self.enc1(x)
        second = self.enc2(self.pool(first))
        center = self.bottom(self.pool(second))
        decoded = self.dec2(torch.cat([self.up2(center), second], dim=1))
        return self.head(self.dec1(torch.cat([self.up1(decoded), first], dim=1)))


def phantom(seed, size=96):
    rng = np.random.default_rng(seed)
    axis = np.linspace(-1, 1, size, dtype=np.float32)
    z, y, x = np.ogrid[:size, :size, :size]
    z, y, x = axis[z], axis[y], axis[x]
    r = (x/.81)**2 + (y/.94)**2 + (z/.86)**2
    signal = .41 + .06*np.sin(29*x + 4*np.cos(16*y+z*4))*np.cos(17*y+4*z)
    volume = np.select([r < .80, r < .87, r < .96], [signal, .14, .63], default=.02)
    volume[((abs(x)-.12)/.075)**2 + (y/.25)**2 + (z/.28)**2 < 1] = .12
    cx = rng.choice([-1,1]) * rng.uniform(.22,.39)
    cy, cz = rng.uniform(-.21,.21), rng.uniform(-.15,.15)
    rx, ry, rz = rng.uniform(.12,.23,3)
    distance = ((x-cx)/rx)**2 + ((y-cy)/ry)**2 + ((z-cz)/rz)**2
    label = distance < 1 + .12*np.sin(24*y + 9*x)
    volume[label] = rng.uniform(.80,.96)
    volume += rng.normal(0,.035,volume.shape)
    return np.clip(volume,0,1).astype('float32'), label


def infer(image):
    model = UNet()
    model.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    model.eval()
    with torch.inference_mode():
        x = torch.from_numpy(image[:, None])
        return torch.cat([model(batch).sigmoid() for batch in x.split(8)])[:,0].numpy()


def metrics(pred, truth):
    overlap = np.count_nonzero(pred & truth)
    total = np.count_nonzero(pred) + np.count_nonzero(truth)
    if not total:
        return dict(dice=1., iou=1.)
    return dict(dice=2*overlap/total, iou=overlap/(total-overlap))


if __name__ == '__main__':
    torch.manual_seed(42)
    model = UNet()
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([8.]))
    rng = np.random.default_rng(42)
    images, masks = [], []
    for seed in range(32):
        image, mask = phantom(seed,64)
        positive = np.flatnonzero(mask.any((1,2)))
        subset = np.r_[rng.choice(positive,12), rng.integers(0,64,4)]
        images.extend(image[subset])
        masks.extend(mask[subset])
    x, y = [torch.tensor(np.stack(a)[:,None],dtype=torch.float32) for a in (images,masks)]
    for step in range(400):
        indices = torch.randint(len(x),(12,))
        logits = model(x[indices])
        target = y[indices]
        prob = logits.sigmoid()
        loss = loss_fn(logits,target) + 1 - (2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(model.state_dict(), WEIGHTS)
    for seed in [100,101,102]:
        data, truth = phantom(seed)
        print(seed, metrics(infer(data) >= .5, truth))
