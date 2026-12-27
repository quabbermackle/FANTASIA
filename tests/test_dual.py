import numpy as np

COMPARE_JAX = False
if COMPARE_JAX:
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)

from context import fantasia
from fantasia.dual import Dual, df, partial_di, rank2_tensor_partials, sin, cos

x = np.pi/2.
y = Dual(np.pi/2., 1.0)

print(f'sin x = {sin(x)}')
print(f'sin y = {sin(y)}')

print(f'df(sin, x) = {df(sin, x)}')

def test(xy):
    return sin(xy[0]) * sin(xy[1])
    
xy = np.array([np.pi/3., np.pi/4.])

print(f'ddi(test, 0) = {partial_di(test, xy, 0)}')
print(f'ddi(test, 1) = {partial_di(test, xy, 1)}')

f, df = rank2_tensor_partials(test, xy)
print(f'partials of \n{f}\n are \n{df}\n')

if COMPARE_JAX:
    jxy = jnp.array(xy)

    def jtest(xy):
        return jnp.sin(xy[0]) * jnp.sin(xy[1])

    print(f'jax jacobian \n{jax.jacfwd(jtest)(jxy)}\n')
