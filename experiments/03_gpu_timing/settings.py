# (run length, signal fraction in units of 1/2^32, pairs per batch, threshold)
# Values rounded before acquisition.
R = 8192
PLANS = [(2,3865470566,32,6),(3,3435973837,32,6),
         (4,3092376453,32,6),(3456,7945689,8,9),(12288000,8590,1,12)]
CARDS = {'A':(1,710341), 'B':(2,182421)}
def seed_for(seed,n): return seed*10**9+n
