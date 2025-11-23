#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import datetime

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from model import Baseline, ResidualWrapper, FeedBack
from data_utils import data_to_train_sets, WindowGenerator

MAX_EPOCHS = 20

def compile_and_fit(model, window, patience=2):
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss',
                                                      patience=patience,
                                                      mode='min')

    model.compile(loss=tf.keras.losses.MeanSquaredError(),
                  optimizer=tf.keras.optimizers.Adam(),
                  metrics=[tf.keras.metrics.MeanAbsoluteError()])

    history = model.fit(window.train, epochs=MAX_EPOCHS,
                        validation_data=window.val,
                        callbacks=[early_stopping])
    return history




data_path = "/data/LTC_EUR.h5"
data = pd.read_hdf(data_path, key="train_X", mode='r')

train, val, test, train_mean, train_std, column_indices = data_to_train_sets(data)

# window generator initialisation
single_step_window = WindowGenerator(
        input_width=36, label_width=1, shift=12,
        train_df=train, val_df=val, test_df=test,
        label_columns=['close']
)
wide_window = WindowGenerator(
        input_width=36, label_width=36, shift=12,
        train_df=train, val_df=val, test_df=test,
        label_columns=['close']
)
CONV_WIDTH = 3
conv_window = WindowGenerator(
        input_width=CONV_WIDTH,
        label_width=1,
        shift=1,
        train_df=train,
        val_df=val,
        test_df=test,
        label_columns=['close']
)
LABEL_WIDTH = 24
INPUT_WIDTH = LABEL_WIDTH + (CONV_WIDTH - 1)
wide_conv_window = WindowGenerator(
        input_width=INPUT_WIDTH,
        label_width=LABEL_WIDTH,
        shift=1,
        train_df=train,
        val_df=val,
        test_df=test,
        label_columns=['close']
)

multi_output_single_step_window = WindowGenerator(
        input_width=36, label_width=1, shift=12,
        train_df=train, val_df=val, test_df=test,
)
multi_output_wide_window = WindowGenerator(
        input_width=36, label_width=36, shift=12,
        train_df=train, val_df=val, test_df=test,
)
CONV_WIDTH = 3
multi_output_conv_window = WindowGenerator(
        input_width=CONV_WIDTH,
        label_width=1,
        shift=1,
        train_df=train,
        val_df=val,
        test_df=test,
)
LABEL_WIDTH = 24
INPUT_WIDTH = LABEL_WIDTH + (CONV_WIDTH - 1)
multi_output_wide_conv_window = WindowGenerator(
        input_width=INPUT_WIDTH,
        label_width=LABEL_WIDTH,
        shift=1,
        train_df=train,
        val_df=val,
        test_df=test,
)


# result storage
val_performance = {}
performance = {}
multi_val_performance = {}
multi_performance = {}

def test_baseline():
    baseline = Baseline(label_index=column_indices['close'])

    baseline.compile(loss=tf.keras.losses.MeanSquaredError(),
                                      metrics=[tf.keras.metrics.MeanAbsoluteError()])

    val_performance['Baseline'] = baseline.evaluate(single_step_window.val)
    performance['Baseline'] = baseline.evaluate(single_step_window.test, verbose=0)

class MultiStepLastBaseline(tf.keras.Model):
    def call(self, inputs):
        return tf.tile(inputs[:, -1:, :], [1, OUT_STEPS, 1])

def test_lastbaseline():
    last_baseline = MultiStepLastBaseline()
    last_baseline.compile(loss=tf.keras.losses.MeanSquaredError(),
                          metrics=[tf.keras.metrics.MeanAbsoluteError()])

    multi_val_performance['Last'] = last_baseline.evaluate(multi_window.val)
    multi_performance['Last'] = last_baseline.evaluate(multi_window.test, verbose=0)
    multi_window.plot(model=last_baseline,plot_name="multi_step_lastbaseline")

class RepeatBaseline(tf.keras.Model):
    def call(self, inputs):
        return inputs

def test_repeatbaseline():
    repeat_baseline = RepeatBaseline()
    repeat_baseline.compile(loss=tf.keras.losses.MeanSquaredError(),
                            metrics=[tf.keras.metrics.MeanAbsoluteError()])

    multi_val_performance['Repeat'] = repeat_baseline.evaluate(multi_window.val)
    multi_performance['Repeat'] = repeat_baseline.evaluate(multi_window.test, verbose=0)
    multi_window.plot(model=repeat_baseline, plot_name="multi_step_repeatbaseline")


# linear model
def test_linear():
    linear = tf.keras.Sequential([
            tf.keras.layers.Dense(units=1)

    ])

    history = compile_and_fit(linear, multi_output_single_step_window)

    val_performance['Linear'] = linear.evaluate(multi_output_single_step_window.val)
    performance['Linear'] = linear.evaluate(multi_output_single_step_window.test, verbose=0)

    wide_window.plot(model=linear, plot_col='close', plot_name="ltc_linear")

# Dense model

def test_dense():
    dense = tf.keras.Sequential([
            tf.keras.layers.Dense(units=64, activation='relu'),
            tf.keras.layers.Dense(units=64, activation='relu'),
            tf.keras.layers.Dense(units=1)

    ])

    history = compile_and_fit(dense, multi_output_single_step_window)

    val_performance['Dense'] = dense.evaluate(multi_output_single_step_window.val)
    performance['Dense'] = dense.evaluate(multi_output_single_step_window.test, verbose=0)
    wide_window.plot(model=dense, plot_col='close', plot_name="ltc_dense")


# test_baseline()
# test_linear()
# test_dense()

# let's try to use model that take into account the different time step
for name, value in performance.items():
    print(f'{name:15s}: {value[1]:0.4f}')

def test_multi_step_dense():
    multi_step_dense = tf.keras.Sequential([
            # Shape: (time, features) => (time*features)
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(units=32, activation='relu'),
            tf.keras.layers.Dense(units=32, activation='relu'),
            tf.keras.layers.Dense(units=1),
            # Add back the time dimension.
            # Shape: (outputs) => (1, outputs)
            tf.keras.layers.Reshape([1, -1]),

    ])

    history = compile_and_fit(multi_step_dense, multi_output_conv_window)
    val_performance['Multi step dense'] = multi_step_dense.evaluate(multi_output_conv_window.val)
    performance['Multi step dense'] = multi_step_dense.evaluate(multi_output_conv_window.test, verbose=0)

    # FIXME shape issue
    #multi_output_wide_conv_window.plot(model=multi_step_dense, plot_col='close', plot_name="ltc_dense_multi")
# conv model

def test_conv_model():
    conv_model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(filters=32,
                               kernel_size=(CONV_WIDTH,),
                               activation='relu'),
        tf.keras.layers.Dense(units=32, activation='relu'),
        tf.keras.layers.Dense(units=1),
    ])

    print("Conv model on `conv_window`")
    print('Input shape:', conv_window.example[0].shape)
    print('Output shape:', conv_model(multi_output_conv_window.example[0]).shape)

    history = compile_and_fit(conv_model, multi_output_conv_window)

    val_performance['Conv'] = conv_model.evaluate(multi_output_conv_window.val)
    performance['Conv'] = conv_model.evaluate(multi_output_conv_window.test, verbose=0)
    multi_output_wide_conv_window.plot(model=conv_model, plot_col='close', plot_name="ltc_conv" )

# lstm model
def test_lstm_model():
    lstm_model = tf.keras.models.Sequential([
            # Shape [batch, time, features] => [batch, time, lstm_units]
            tf.keras.layers.LSTM(32, return_sequences=True),
            # Shape => [batch, time, features]
            tf.keras.layers.Dense(units=1)
    ])
    history = compile_and_fit(lstm_model, multi_output_wide_window)

    val_performance['LSTM'] = lstm_model.evaluate(multi_output_wide_window.val)
    performance['LSTM'] = lstm_model.evaluate(multi_output_wide_window.test, verbose=0)

    # FIXME shape issue
    multi_output_wide_window.plot(model=lstm_model, plot_col='close', plot_name="ltc_lstm")


# test_multi_step_dense()
# test_baseline()
# test_linear()
# test_dense()
# test_conv_model()
test_lstm_model()
