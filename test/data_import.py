#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import datetime

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf

data_path = "/data/LTC_EUR.h5"

data = pd.read_hdf(data_path, key="train_X", mode='r')
print(data.head)
print(data.describe().transpose())

fft = tf.signal.rfft(data['close'])
f_per_dataset = np.arange(0, len(fft))

n_samples_h = len(data['close'])
hours_per_year = 24*365.2524
years_per_dataset = n_samples_h/(hours_per_year)

f_per_year = f_per_dataset/years_per_dataset
plt.step(f_per_year, np.abs(fft))
plt.xscale('log')
plt.ylim(0, 700000)
plt.xlim([0.1, max(plt.xlim())])
plt.xticks([1, 365.2524], labels=['1/Year', '1/day'])
_ = plt.xlabel('Frequency (log scale)')
plt.savefig(f"/result/fft_of_ltc_eur.pdf")


