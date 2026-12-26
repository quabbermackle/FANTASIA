import numpy as np

class Dual:
  size = 1
  shape = (1,)

  def __init__(self, first, second):
    self.f = first
    self.s = second

  def __repr__(self):
    return f'f: {self.f}, df: {self.s}'

  def __mul__(self,other):
    if isinstance(other,Dual):
      return Dual(self.f*other.f, self.s*other.f+self.f*other.s)
    else:
      return Dual(self.f*other, self.s*other)

  def __rmul__(self,other):
    if isinstance(other,Dual):
      return Dual(self.f*other.f, self.s*other.f+self.f*other.s)
    else:
      return Dual(self.f*other, self.s*other)

  def __add__(self,other):
    if isinstance(other,Dual):
      return Dual(self.f+other.f, self.s+other.s)
    else:
      return Dual(self.f+other,self.s)

  def __radd__(self,other):
    if isinstance(other,Dual):
      return Dual(self.f+other.f, self.s+other.s)
    else:
      return Dual(self.f+other,self.s)

  def __sub__(self,other):
    if isinstance(other,Dual):
      return Dual(self.f-other.f, self.s-other.s)
    else:
      return Dual(self.f-other,self.s)

  def __rsub__(self, other):
    return Dual(other, 0) - self

  def __truediv__(self,other):
    ''' when the first component of the divisor is not 0 '''
    if isinstance(other,Dual):
      return Dual(self.f/other.f, (self.s*other.f-self.f*other.s)/(other.f**2.))
    else:
      return Dual(self.f/other, self.s/other)

  def __rtruediv__(self, other):
    return Dual(other, 0).__truediv__(self)

  def __neg__(self):
      return Dual(-self.f, -self.s)

  def __pow__(self, power):
    return Dual(self.f**power,self.s * power * self.f**(power - 1))

  def sin(self):
    return Dual(np.sin(self.f),self.s*np.cos(self.f))

  def cos(self):
    return Dual(np.cos(self.f),-self.s*np.sin(self.f))

  def tan(self):
    return sin(self)/cos(self)

  def log(self):
    return Dual(np.log(self.f),self.s/self.f)

  def exp(self):
    return Dual(np.exp(self.f),self.s*np.exp(self.f))

def df(func,x):
  # derivative of a scalar function of one variable
    funcDual = func(Dual(x,1.))
    if isinstance(funcDual,Dual):
        return funcDual.s
    else:
        ''' this is for when the function is a constant, e.g. gtt:=0 '''
        return 0

def partial_di(func, x: np.ndarray, wrt: int, output_Dual: bool = False):
  # partial derivative of scalar function of multiple variables
  # wrt = index to take deriv with respect to

  dx = []
  for i in range(x.size):
    if i == wrt:
      # diff index starts with s = 1
      s = 1.
    if i != wrt:
      # all others have zero deriv
      s = 0.

    dx.append(Dual(x[i], s))

  ddi = func(np.array(dx)) # partial wrt i

  if isinstance(ddi, Dual):
    if output_Dual:
      return ddi
    else:
      return ddi.s

  elif isinstance(ddi, np.ndarray):
    if output_Dual:
      return ddi
    else:
      out = np.array([i.s for i in ddi])
      return out.reshape(ddi.shape)

  else:
    ''' this is for when the function is a constant, e.g. gtt:=0 '''
    return 0.

def jacobian(func, x: np.ndarray):
  
  dg = np.array([partial_di(func, x, i, True) for i in np.arange(x.size)])

  dgvec = dg.flatten()
  if isinstance(dgvec[0], Dual):
    g = np.array([dgvec[i].f for i in np.arange(dg.size)]).reshape(dg.shape)
    jac = np.array([dgvec[i].s for i in np.arange(dg.size)]).reshape(dg.shape)
  else:
    ''' this is for when the function is a constant, e.g. gtt:=0 '''
    g = dg
    jac = np.zeros_like(dg)

  return g[...,0], jac

def sin(arg):
    if isinstance(arg, Dual):
        return arg.sin()
    else:
        return np.sin(arg)

def cos(arg):
    if isinstance(arg, Dual):
        return arg.cos()
    else:
        return np.cos(arg)

def tan(arg):
    if isinstance(arg, Dual):
        return arg.tan()
    else:
        return np.tan(arg)
  
def log(arg):
    if isinstance(arg, Dual):
        return arg.log()
    else:
        return np.log(arg)
  
def exp(arg):
    if isinstance(arg, Dual):
        return arg.exp()
    else:
        return np.exp(arg)
