"""
YOLO11 Model Implementation using Keras 3
Optimized for Zynq-7020 FPGA deployment
"""

import keras
from keras import layers, models, ops
import numpy as np


class C2f(layers.Layer):
    """C2f module: CSPNet bottleneck with 2 convolutions"""

    def __init__(self, filters, n=1, shortcut=False, e=0.5, **kwargs):
        super().__init__(**kwargs)
        self.c = int(filters * e)
        self.cv1 = layers.Conv2D(2 * self.c, 1, 1, padding='same')
        self.cv2 = layers.Conv2D(filters, 1, 1, padding='same')
        self.m = [Bottleneck(self.c, self.c, shortcut, e=1.0) for _ in range(n)]

    def call(self, x, training=None):
        y = self.cv1(x)
        y = ops.split(y, 2, axis=-1)
        y_out = list(y)
        for m in self.m:
            y_out.append(m(y_out[-1], training=training))
        return self.cv2(ops.concatenate(y_out, axis=-1))


class Bottleneck(layers.Layer):
    """Standard bottleneck"""

    def __init__(self, c1, c2, shortcut=True, e=0.5, **kwargs):
        super().__init__(**kwargs)
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, 3, 1)
        self.add = shortcut and c1 == c2

    def call(self, x, training=None):
        y = self.cv2(self.cv1(x, training=training), training=training)
        return x + y if self.add else y


class Conv(layers.Layer):
    """Standard convolution with BatchNorm and activation"""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True, **kwargs):
        super().__init__(**kwargs)
        self.conv = layers.Conv2D(c2, k, s, padding='same' if p is None else p,
                                   groups=g, use_bias=False)
        self.bn = layers.BatchNormalization()
        self.act = layers.Activation('silu') if act else layers.Identity()

    def call(self, x, training=None):
        return self.act(self.bn(self.conv(x), training=training))


class SPPF(layers.Layer):
    """Spatial Pyramid Pooling - Fast"""

    def __init__(self, c1, c2, k=5, **kwargs):
        super().__init__(**kwargs)
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = layers.MaxPooling2D(pool_size=k, strides=1, padding='same')

    def call(self, x, training=None):
        x = self.cv1(x, training=training)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(ops.concatenate([x, y1, y2, y3], axis=-1), training=training)


class DFL(layers.Layer):
    """Distribution Focal Loss layer"""

    def __init__(self, c1=16, **kwargs):
        super().__init__(**kwargs)
        self.c1 = c1
        # Create softmax weights for distribution
        w = ops.arange(c1, dtype='float32')
        self.conv = layers.Conv2D(1, 1, use_bias=False)
        self.conv.build((None, None, None, c1))
        self.conv.set_weights([w.reshape(1, 1, c1, 1)])
        self.conv.trainable = False

    def call(self, x):
        b, h, w, c = ops.shape(x)
        # Reshape to (b, h, w, 4, c1)
        x = ops.reshape(x, (b, h, w, 4, self.c1))
        x = ops.softmax(x, axis=-1)
        # Apply distribution
        x = self.conv(x)
        return ops.reshape(x, (b, h, w, 4))


class Detect(layers.Layer):
    """YOLO Detect head for detection"""

    def __init__(self, nc=80, ch=(), **kwargs):
        super().__init__(**kwargs)
        self.nc = nc
        self.nl = len(ch)  # number of detection layers
        self.reg_max = 16  # DFL channels
        self.no = nc + self.reg_max * 4
        self.stride = [8, 16, 32]

        # Build detection layers
        self.cv2 = []
        self.cv3 = []
        for c in ch:
            self.cv2.append(self._make_head(c, 4 * self.reg_max))
            self.cv3.append(self._make_head(c, self.nc))

        self.dfl = DFL(self.reg_max)

    def _make_head(self, c1, c2):
        """Create detection head"""
        return models.Sequential([
            Conv(c1, c1, 3),
            Conv(c1, c1, 3),
            layers.Conv2D(c2, 1)
        ])

    def call(self, x, training=None):
        """Forward pass"""
        outputs = []
        for i in range(self.nl):
            # Box regression
            box = self.cv2[i](x[i], training=training)
            # Classification
            cls = self.cv3[i](x[i], training=training)

            # Reshape outputs
            b, h, w, _ = ops.shape(box)
            box = ops.reshape(box, (b, h, w, 4, self.reg_max))
            box = ops.reshape(self.dfl(box), (b, h * w, 4))
            cls = ops.reshape(cls, (b, h * w, self.nc))

            outputs.append(ops.concatenate([box, cls], axis=-1))

        return ops.concatenate(outputs, axis=1)


class YOLO11(models.Model):
    """YOLO11 Model for Object Detection"""

    def __init__(self, nc=80, input_shape=(224, 224, 3), **kwargs):
        super().__init__(**kwargs)
        self.nc = nc

        # Backbone
        self.stem = Conv(3, 32, 3, 2)  # P1
        self.stage1 = Conv(32, 64, 3, 2)  # P2
        self.c2f1 = C2f(64, n=1)

        self.stage2 = Conv(64, 128, 3, 2)  # P3
        self.c2f2 = C2f(128, n=2)

        self.stage3 = Conv(128, 256, 3, 2)  # P4
        self.c2f3 = C2f(256, n=2)

        self.stage4 = Conv(256, 512, 3, 2)  # P5
        self.c2f4 = C2f(512, n=1)
        self.sppf = SPPF(512, 512)

        # Neck - FPN
        self.up1 = layers.UpSampling2D(2)
        self.c2f5 = C2f(768, n=1)  # 512 + 256

        self.up2 = layers.UpSampling2D(2)
        self.c2f6 = C2f(384, n=1)  # 256 + 128

        # Head - PAN
        self.down1 = Conv(256, 256, 3, 2)
        self.c2f7 = C2f(512, n=1)  # 256 + 256

        self.down2 = Conv(256, 256, 3, 2)
        self.c2f8 = C2f(768, n=1)  # 256 + 512

        # Detection head
        self.detect = Detect(nc=nc, ch=(256, 256, 512))

    def call(self, x, training=None):
        # Backbone
        x1 = self.stem(x, training=training)
        x2 = self.c2f1(self.stage1(x1, training=training), training=training)
        x3 = self.c2f2(self.stage2(x2, training=training), training=training)
        x4 = self.c2f3(self.stage3(x3, training=training), training=training)
        x5 = self.sppf(self.c2f4(self.stage4(x4, training=training), training=training), training=training)

        # Neck - FPN
        p5 = x5
        p4 = self.c2f5(ops.concatenate([self.up1(p5), x4], axis=-1), training=training)
        p3 = self.c2f6(ops.concatenate([self.up2(p4), x3], axis=-1), training=training)

        # Head - PAN
        n3 = p3
        n4 = self.c2f7(ops.concatenate([self.down1(n3, training=training), p4], axis=-1), training=training)
        n5 = self.c2f8(ops.concatenate([self.down2(n4, training=training), p5], axis=-1), training=training)

        # Detection
        return self.detect([n3, n4, n5], training=training)

    def get_config(self):
        config = super().get_config()
        config.update({"nc": self.nc})
        return config


def create_yolo11(num_classes=80, input_shape=(224, 224, 3)):
    """Create YOLO11 model"""
    model = YOLO11(nc=num_classes, input_shape=input_shape)
    model.build((None, *input_shape))
    return model


if __name__ == "__main__":
    # Test model creation
    model = create_yolo11(num_classes=80, input_shape=(224, 224, 3))
    model.summary()

    # Test forward pass
    test_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
    output = model(test_input, training=False)
    print(f"Output shape: {output.shape}")
