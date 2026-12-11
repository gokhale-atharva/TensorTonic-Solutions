import jax
import jax.numpy as jnp

def mixed_precision_step(params, x, y, loss_scale, good_steps, lr, growth_interval):
    """
    Returns: dict with loss, params, loss_scale, good_steps and grads_finite
    """
    def scaled_loss(master):
        w = master["w"].astype(jnp.bfloat16)
        b = master["b"].astype(jnp.bfloat16)
        pred = x.astype(jnp.bfloat16) @ w + b
        loss = jnp.mean((pred.astype(jnp.float32) - y) ** 2)
        return loss * loss_scale, loss

    scaled_grads, loss = jax.grad(scaled_loss, has_aux=True)(params)
    grads = jax.tree.map(lambda g: g / loss_scale, scaled_grads)
    finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads)]))
    new_params = jax.tree.map(lambda p, g: jnp.where(finite, p - lr * g, p), params, grads)
    steps = jnp.where(finite, good_steps + 1, 0)
    grow = finite & (steps >= growth_interval)
    new_scale = jnp.where(finite, jnp.where(grow, loss_scale * 2, loss_scale), jnp.maximum(loss_scale / 2, 1.0))
    return {
        "loss": loss,
        "params": new_params,
        "loss_scale": new_scale,
        "good_steps": jnp.where(grow, 0, steps).astype(jnp.int32),
        "grads_finite": finite,
    }
