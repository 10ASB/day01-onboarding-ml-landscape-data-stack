"""Install pydataset pandas numpy scikit-learn. Titanic rows represent groups."""
from timeit import timeit
from io import StringIO
import numpy as np
import pandas as pd
from pydataset import data
from sklearn.datasets import load_iris

a = np.arange(10000)
for fn in [lambda: a*a, lambda: [x*x for x in a]]:
    np.testing.assert_array_equal(fn(), a**2)
    print('Seconds for 100 passes', timeit(fn, number=100))
iris = load_iris(as_frame=True).frame
print('Iris rows', len(iris), 'missing', iris.isna().sum().sum(),
      'class sizes', iris.target.value_counts().to_dict(),
      'longest mean petals', iris.groupby('target')['petal length (cm)'].mean().idxmax(),
      'petal length/width correlation', iris.iloc[:,2].corr(iris.iloc[:,3]))
table = pd.read_csv(StringIO(data('Titanic').to_csv(index=False)))
assert table.Freq.sum() == 2201
# Group rows have unequal weights. Show how a row average distorts survival.
survivors = table.Survived.eq('Yes')
weighted = np.average(survivors, weights=table.Freq)
print('Unweighted share of group rows marked Yes', survivors.mean())
print('Passenger-weighted survival', weighted)
np.testing.assert_allclose(weighted, 711/2201)
print('Total aboard', table.Freq.sum())
for key in ['Class','Sex','Age']:
    counts = table.groupby([key,'Survived']).Freq.sum().unstack()
    print('Survival by', key, counts.Yes/counts.sum(axis=1))

# Reconstruct overall survival from class-level rates and passenger counts.
by_class = table.groupby(['Class', 'Survived']).Freq.sum().unstack(fill_value=0)
by_class['aboard'] = by_class.Yes + by_class.No
by_class['survival'] = by_class.Yes / by_class.aboard
by_class['share_of_survivors'] = by_class.Yes / by_class.Yes.sum()
print('Chance of surviving within each class versus share of all survivors')
print(by_class[['aboard', 'survival', 'share_of_survivors']])
np.testing.assert_allclose(by_class.share_of_survivors.sum(), 1)
np.testing.assert_allclose(np.average(by_class.survival, weights=by_class.aboard), weighted)
