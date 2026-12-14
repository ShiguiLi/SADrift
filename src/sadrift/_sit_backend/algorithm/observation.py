"""Model observation tap retained without the archived standalone sampler."""


class ObservationTap:
    def __init__(self,model):self.model=model;self.last=None;self.calls=0
    @property
    def training(self):return self.model.training
    @property
    def patch_size(self):return self.model.patch_size
    def __call__(self,*args,**kwargs):
        raw=self.model(*args,**kwargs);self.last=raw.detach();self.calls+=1
        return raw
