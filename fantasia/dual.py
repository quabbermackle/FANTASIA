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
    elif isinstance(other,np.ndarray):
      return np.array([self.__mul__(i) for i in other]).reshape(other.shape)
    else:
      return Dual(self.f*other, self.s*other)

  def __rmul__(self,other):
    if isinstance(other,Dual):
      return Dual(self.f*other.f, self.s*other.f+self.f*other.s)
    elif isinstance(other,np.ndarray):
      return np.array([self.__rmul__(i) for i in other]).reshape(other.shape)
    else:
      return Dual(self.f*other, self.s*other)

  def __add__(self,other):
    if isinstance(other,Dual):
      return Dual(self.f+other.f, self.s+other.s)
    elif isinstance(other,np.ndarray):
      return np.array([self.__add__(i) for i in other]).reshape(other.shape)
    else:
      return Dual(self.f+other,self.s)

  def __radd__(self,other):
    if isinstance(other,Dual):
      return Dual(self.f+other.f, self.s+other.s)
    elif isinstance(other,np.ndarray):
      return np.array([self.__radd__(i) for i in other]).reshape(other.shape)
    else:
      return Dual(self.f+other,self.s)

  def __sub__(self,other):
    if isinstance(other,Dual):
      return Dual(self.f-other.f, self.s-other.s)
    elif isinstance(other,np.ndarray):
      return np.array([self.__sub__(i) for i in other]).reshape(other.shape)
    else:
      return Dual(self.f-other,self.s)

  def __rsub__(self, other):
    if isinstance(other,np.ndarray):
      return np.array([self.__rsub__(i) for i in other]).reshape(other.shape)
    else:
      return Dual(other, 0) - self

  def __truediv__(self,other):
    ''' when the first component of the divisor is not 0 '''
    if isinstance(other,Dual):
      return Dual(self.f/other.f, (self.s*other.f-self.f*other.s)/(other.f**2.))
    elif isinstance(other,np.ndarray):
      return np.array([self.__truediv__(i) for i in other]).reshape(other.shape)
    else:
      return Dual(self.f/other, self.s/other)

  def __rtruediv__(self, other):
    if isinstance(other,np.ndarray):
      return np.array([self.__rtruediv__(i) for i in other]).reshape(other.shape)
    else:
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

def df(func, x: float):
  # derivative of a scalar function of one variable
    funcDual = func(Dual(x,1.))
    if isinstance(funcDual,Dual):
        return funcDual.s
    else:
        ''' this is for when the function is a constant, e.g. gtt:=0 '''
        return 0.

def partial_di(func, x: np.ndarray, wrt: int, output_Dual: bool = False) -> np.ndarray:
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
      return np.array(ddi)
    else:
      return np.array(ddi.s)

  elif isinstance(ddi, np.ndarray):
    if output_Dual:
      return ddi
    else:
      out = np.array([i.s if isinstance(i, Dual) else 0. for i in ddi])
      return out.reshape(ddi.shape)

  else:
    ''' this is for when the function is a constant, e.g. gtt:=0 '''
    return np.array(0.)
  
def rank2_tensor_partials(func, x: np.ndarray):
  
  n = x.size
  dg = np.zeros((n,n,n), dtype=Dual)
  g = np.zeros((n,n), dtype=np.float64)
  partials = np.zeros_like(dg, dtype=np.float64)
  
  for k in range(n):
    
    dg[:,:,k] = partial_di(func, x, k, True)
    
    for i in range(n):
      for j in range(n):
            
        if isinstance(dg[i,j,k], Dual):
            if k == 0:
                g[i,j] = dg[i,j,k].f
            
            partials[i,j,k] = dg[i,j,k].s
            
        else:
            ''' this is for when the function is a constant, e.g. gtt:=0 '''
            if k == 0:
                g[i,j] = dg[i,j,k]
                
            partials[i,j,k] = 0.

  return g, partials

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
