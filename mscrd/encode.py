from .base import *
import torch, torchvision, cv2, io
from PIL import Image
from torchvision.transforms import Resize, CenterCrop
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

nets = {}
device = os.getenv('MS_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
weights = Path(
    os.getenv('MS_WEIGHTS',
              Path.home() / '.cache/torch/hub/checkpoints'))
models = {
    'R18': 'resnet18-f37072fd.pth',
    'R50': 'resnet50-19c8e357.pth',
    'ViT-B16': 'vit_b_16-c867db91.pth'
}
torch.set_num_threads(2)
cv2.setNumThreads(1)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False


def tensor(x):
    return torch.from_numpy(np.stack(x)).to(device).permute(0, 3, 1,
                                                            2).float() / 255


def crop(im):
    return CenterCrop(224)(Resize(256)(im))


def distort(x, j, noise=None):
    if j < 3:
        buf = io.BytesIO()
        x.save(buf, 'JPEG', quality=[60, 30, 10][j], subsampling=2)
        return Image.open(buf).convert('RGB')
    if j < 6:
        return Image.fromarray(
            cv2.GaussianBlur(np.asarray(x), (0, 0),
                             [.015, .03, .05][j - 3] * min(x.size),
                             borderType=cv2.BORDER_REFLECT_101))
    return Image.fromarray(
        np.rint(
            np.clip(
                np.asarray(x) + noise * ([.02, .05, .10][j - 6] * 255), 0,
                255)).astype('uint8'))


def net(key):
    if key in nets: return nets[key]
    p = weights / models[key]
    assert sha(p) == read(J / 'weights.json')[p.name]
    model = {
        'R18': torchvision.models.resnet18,
        'R50': torchvision.models.resnet50,
        'ViT-B16': torchvision.models.vit_b_16
    }[key](weights=None)
    model.load_state_dict(torch.load(p, map_location='cpu', weights_only=True))
    if key == 'ViT-B16': model.heads = torch.nn.Identity()
    else: model.fc = torch.nn.Identity()
    nets[key] = model.eval().requires_grad_(False).to(device)
    return nets[key]


def feature(key, x, extra):
    model = net(key)
    stats = []
    hooks = []

    def capture(m, i, z):
        if z.ndim == 3: z = z[:, 1:].transpose(1, 2)
        sd, u = torch.std_mean(z, tuple(range(2, z.ndim)), unbiased=False)
        stats.extend([u, sd])

    if key == 'ViT-B16': layers = [model.encoder.layers[l] for l in (2, 5)]
    elif extra:
        layers = [
            model.maxpool, model.layer1, model.layer2, model.layer3,
            model.layer4
        ]
    else:
        layers = [model.layer1, model.layer2]
    for layer0 in layers:
        hooks.append(layer0.register_forward_hook(capture))
    deep = model(x)
    for handle in hooks:
        handle.remove()
    return torch.cat(stats + [deep], 1).cpu().numpy()


def splitfeat(key, h):
    dim = {'R18': 512, 'R50': 2048, 'ViT-B16': 768}[key]
    deep = h[:, -dim:].astype(float)
    deep /= np.maximum(np.linalg.norm(deep, axis=1, keepdims=True), 1e-12)
    return h[:, :-dim], deep


def dataset(tag):
    if tag == 'F20':
        root = Path(os.environ['IMAGENET_ROOT'])
        df = pd.read_csv(J / 'split.csv.gz')

        def read_image(row):
            path = root / row.path
            if not path.exists() and row.path.startswith('val/'):
                path = root / 'val' / path.name
            data = path.read_bytes()
            assert dig(data) == row.sha256, row.path
            im = Image.open(io.BytesIO(data)).convert('RGB')
            assert dig(str(im.size).encode() + im.tobytes()) == row.pixels
            return im
    else:
        df = pd.read_csv(J /
                         'C10_identity.csv.gz').rename(columns={'label': 'k'})
        cifar = torchvision.datasets.CIFAR10(os.environ['CIFAR_ROOT'],
                                             train=True,
                                             download=False)

        def read_image(row):
            x = cifar.data[row.id]
            assert dig(
                x.tobytes()) == row.pixel and cifar.targets[row.id] == row.k
            return Image.fromarray(x)

    return df, read_image


def parameters(p):
    K = 20 if p.startswith('F') else 10
    dc = load(W / f'{p}_Dc.npz')
    r = load(W / f'{p}_R.npz')

    def scale(x):
        return np.sqrt(
            max(
                x.astype(float).reshape(K, -1, x.shape[-1]).var(
                    1, ddof=1).sum(-1).mean(), 1e-12))

    def center(x):
        return x.astype(float).reshape(K, -1, 3, x.shape[-1]).mean(1)

    a, b = np.split(dc['L'], [{
        'R18': 128,
        'R50': 512,
        'ViT-B16': 1536
    }[p[4:]]], 1)
    return dict(P=center(r['P']),
                L=center(r['L']),
                hP=scale(dc['P']),
                hL=np.sqrt(2) *
                np.repeat([scale(a), scale(b)], [a.shape[1], b.shape[1]]))


@torch.inference_mode()
def extract(p):
    if p not in panels: raise ValueError(p)
    tag, key = p.split('_', 1)
    df, reader = dataset(tag)
    for role in ['F', 'R', 'A', 'Dc', 'Dp', 'E', 'extra']:
        dest = head(p) if role == 'F' else W / f'{p}_{role}.npz'
        if dest.exists(): continue
        rows = list(
            df[df.role == ('E' if role == 'extra' else role)].itertuples())
        if role in ('E', 'extra'):
            need = load(priv(p))['need'].copy()
            need[:, 0] = True
            idx = np.argwhere(need if role == 'E' else ~need)
        else:
            assert np.all(np.diff([row.k for row in rows]) >= 0)
            idx = np.argwhere(
                np.ones((len(rows), 3 if role in ('R', 'A') else 1)))

        def image(i, t):
            im = reader(rows[i])
            return np.asarray(crop(im if not t else distort(im, [0, 1, 4][t])))

        outputs = []
        for start in range(0, len(idx), 96):
            x = tensor([image(i, t) for i, t in idx[start:start + 96]])
            x = torchvision.transforms.functional.normalize(
                x, [.485, .456, .406], [.229, .224, .225])
            outputs.append(feature(key, x, False))
        shallow, deep = splitfeat(key, np.concatenate(outputs))
        if role == 'F':
            probe = LogisticRegression(C=1, max_iter=2000, solver='lbfgs').fit(
                deep, [v.k for v in rows])
            assert np.array_equal(probe.classes_, np.arange(
                df.k.nunique())) and max(probe.n_iter_) < 2000
            save(
                dest,
                dict(w=probe.coef_, b=probe.intercept_,
                     classes=probe.classes_))
        else:
            a = load(head(p))
            v = softmax(deep @ a['w'].T + a['b'], axis=1)
            save(dest, dict(index=idx, P=np.c_[v, v * v], L=shallow))
        print(p, role, len(idx), flush=True)
    if not params(p).exists(): save(params(p), parameters(p))


if __name__ == '__main__':
    for p in sys.argv[1:] or panels:
        extract(p)
