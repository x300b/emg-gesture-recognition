"""EMG window features and standardized nearest-centroid classification."""
import math
import statistics
import random

def extract(window):
    channels=list(zip(*window))
    if not channels or len(window)<2: raise ValueError("Window too short")
    result=[]
    for signal in channels:
        mean=statistics.mean(signal)
        x=[v-mean for v in signal]
        result.extend([statistics.mean(map(abs,x)),math.sqrt(statistics.mean(v*v for v in x)),
            sum(abs(a-b) for a,b in zip(x,x[1:]))/(len(x)-1)])
    return result

class Classifier:
    def fit(self, rows, labels):
        if not rows or len(rows)!=len(labels): raise ValueError("Invalid dataset")
        cols=list(zip(*rows))
        self.scale=[max(statistics.pstdev(c),1e-9) for c in cols]
        self.centers={}
        for label in set(labels):
            group=[row for row,y in zip(rows,labels) if y==label]
            self.centers[label]=[statistics.mean(c) for c in zip(*group)]
    def predict(self,row):
        return min(self.centers,key=lambda label:sum(((a-b)/s)**2 for a,b,s in zip(row,self.centers[label],self.scale)))

if __name__=="__main__":
    rng=random.Random(9)
    def window(a,b): return [(rng.gauss(0,a),rng.gauss(0,b)) for _ in range(128)]
    signatures={"rest":(.02,.02),"fist":(.8,.3),"extend":(.25,.9)}
    rows,labels=[],[]
    for label,levels in signatures.items():
        for _ in range(20):
            rows.append(extract(window(*levels))); labels.append(label)
    model=Classifier();model.fit(rows,labels)
    for label,levels in signatures.items():
        predicted=model.predict(extract(window(*levels)))
        assert predicted==label
        print(label,predicted)

