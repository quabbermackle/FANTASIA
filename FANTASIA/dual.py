import numpy as np

class dual:
  def __init__(self, first, second):
    self.f = first
    self.s = second

  def __repr__(self):
    return f'f: {self.f}, df: {self.s}'

  def __mul__(self,other):
    if isinstance(other,dual):
      return dual(self.f*other.f, self.s*other.f+self.f*other.s)
    else:
      return dual(self.f*other, self.s*other)

  def __rmul__(self,other):
    if isinstance(other,dual):
      return dual(self.f*other.f, self.s*other.f+self.f*other.s)
    else:
      return dual(self.f*other, self.s*other)

  def __add__(self,other):
    if isinstance(other,dual):
      return dual(self.f+other.f, self.s+other.s)
    else:
      return dual(self.f+other,self.s)

  def __radd__(self,other):
    if isinstance(other,dual):
      return dual(self.f+other.f, self.s+other.s)
    else:
      return dual(self.f+other,self.s)

  def __sub__(self,other):
    if isinstance(other,dual):
      return dual(self.f-other.f, self.s-other.s)
    else:
      return dual(self.f-other,self.s)

  def __rsub__(self, other):
    return dual(other, 0) - self

  def __truediv__(self,other):
    ''' when the first component of the divisor is not 0 '''
    if isinstance(other,dual):
      return dual(self.f/other.f, (self.s*other.f-self.f*other.s)/(other.f**2.))
    else:
      return dual(self.f/other, self.s/other)

  def __rtruediv__(self, other):
    return dual(other, 0).__truediv__(self)

  def __neg__(self):
      return dual(-self.f, -self.s)

  def __pow__(self, power):
    return dual(self.f**power,self.s * power * self.f**(power - 1))

  def sin(self):
    return dual(np.sin(self.f),self.s*np.cos(self.f))

  def cos(self):
    return dual(np.cos(self.f),-self.s*np.sin(self.f))

  def tan(self):
    return sin(self)/cos(self)

  def log(self):
    return dual(np.log(self.f),self.s/self.f)

  def exp(self):
    return dual(np.exp(self.f),self.s*np.exp(self.f))

def df(func,x):
  # derivative of a scalar function of one variable
    funcdual = func(dual(x,1.))
    if isinstance(funcdual,dual):
        return funcdual.s
    else:
        ''' this is for when the function is a constant, e.g. gtt:=0 '''
        return 0

def partial_di(obj, func, x: np.ndarray, wrt: int):
  # partial derivative of scalar function of multiple variables
  # wrt = index to take deriv with respect to

  dx = []
  for i in range(x.shape[0]):
    if i == wrt:
      # diff index starts with s = 1
      s = 1.
    if i != wrt:
      # all others have zero deriv
      s = 0.

    dx.append(dual(x[i], s))

  ddi = func(obj, np.array(dx)) # partial wrt i

  if isinstance(ddi, dual):
    return ddi.s
  else:
    ''' this is for when the function is a constant, e.g. gtt:=0 '''
    return 0

def sin(arg):
    if isinstance(arg, dual):
        return arg.sin()
    else:
        return np.sin(arg)

def cos(arg):
    if isinstance(arg, dual):
        return arg.cos()
    else:
        return np.cos(arg)

if __name__ == "__main__":
    x = np.pi/2.
    y = dual(np.pi/2., 1.0)

    print(f'sin x = {sin(x)}')
    print(f'sin y = {sin(y)}')
    
    print(f'df(sin, x) = {df(sin, x)}')

    def test(xy):
      return sin(xy[0]) * sin(xy[1])

    xy = np.array([np.pi/3., np.pi/4.])

    print(f'ddi(test, 0) = {partial_di(test, xy, 0)}')
    print(f'ddi(test, 1) = {partial_di(test, xy, 1)}')


    
