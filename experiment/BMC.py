#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This experiment was created using PsychoPy3 Experiment Builder (v2024.2.3),
    on January 13, 2025, at 11:29
If you publish work using this script the most relevant publication is:

    Peirce J, Gray JR, Simpson S, MacAskill M, Höchenberger R, Sogo H, Kastman E, Lindeløv JK. (2019) 
        PsychoPy2: Experiments in behavior made easy Behav Res 51: 195. 
        https://doi.org/10.3758/s13428-018-01193-y

"""

# --- Import packages ---
from psychopy import locale_setup
from psychopy import prefs
from psychopy import plugins
plugins.activatePlugins()
prefs.hardware['audioLib'] = 'ptb'
prefs.hardware['audioLatencyMode'] = '3'
from psychopy import sound, gui, visual, core, data, event, logging, clock, colors, layout, hardware
from psychopy.tools import environmenttools
from psychopy.constants import (NOT_STARTED, STARTED, PLAYING, PAUSED,
                                STOPPED, FINISHED, PRESSED, RELEASED, FOREVER, priority)

import numpy as np  # whole numpy lib is available, prepend 'np.'
from numpy import (sin, cos, tan, log, log10, pi, average,
                   sqrt, std, deg2rad, rad2deg, linspace, asarray)
from numpy.random import random, randint, normal, shuffle, choice as randchoice
import os  # handy system and path functions
import sys  # to get file system encoding

import psychopy.iohub as io
from psychopy.hardware import keyboard

# Run 'Before Experiment' code from code_14
import pandas as pd
#import os
#import sys
#os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
#sys.coinit_flags = 0
import openpyxl
import random
import os
import uuid
import asyncio
from datetime import datetime
import threading
from tools.multi_cameras_recorder import CameraRecorder
from tools.microphone_class import Microphone
from tools.words_displayer import WordsDisplay

# --- Setup global variables (available in all functions) ---
# create a device manager to handle hardware (keyboards, mice, mirophones, speakers, etc.)
deviceManager = hardware.DeviceManager()
# ensure that relative paths start from the same directory as this script
_thisDir = os.path.dirname(os.path.abspath(__file__))
# store info about the experiment session
psychopyVersion = '2024.2.3'
expName = 'BMC'  # from the Builder filename that created this script
# information about this experiment
expInfo = {
    'participant_1': '',
    'participant_2': '',
    'p1_height': '',
    'p1_weight': '',
    'p2_height': '',
    'p2_weight': '',
    'condition': ["condition_pair_with_board","condition_pair_no_board"],
    'date|hid': data.getDateStr(),
    'expName|hid': expName,
    'psychopyVersion|hid': psychopyVersion,
}

# --- Define some variables which will change depending on pilot mode ---
'''
To run in pilot mode, either use the run/pilot toggle in Builder, Coder and Runner, 
or run the experiment with `--pilot` as an argument. To change what pilot 
#mode does, check out the 'Pilot mode' tab in preferences.
'''
# work out from system args whether we are running in pilot mode
PILOTING = core.setPilotModeFromArgs()
# start off with values from experiment settings
_fullScr = True
_winSize = [1920, 1080]
# if in pilot mode, apply overrides according to preferences
if PILOTING:
    # force windowed mode
    if prefs.piloting['forceWindowed']:
        _fullScr = False
        # set window size
        _winSize = prefs.piloting['forcedWindowSize']

def showExpInfoDlg(expInfo):
    """
    Show participant info dialog.
    Parameters
    ==========
    expInfo : dict
        Information about this experiment.
    
    Returns
    ==========
    dict
        Information about this experiment.
    """
    # show participant info dialog
    dlg = gui.DlgFromDict(
        dictionary=expInfo, sortKeys=False, title=expName, alwaysOnTop=True
    )
    if dlg.OK == False:
        core.quit()  # user pressed cancel
    # return expInfo
    return expInfo


def setupData(expInfo, dataDir=None):
    """
    Make an ExperimentHandler to handle trials and saving.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    dataDir : Path, str or None
        Folder to save the data to, leave as None to create a folder in the current directory.    
    Returns
    ==========
    psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    # remove dialog-specific syntax from expInfo
    for key, val in expInfo.copy().items():
        newKey, _ = data.utils.parsePipeSyntax(key)
        expInfo[newKey] = expInfo.pop(key)
    
    # data file name stem = absolute path + name; later add .psyexp, .csv, .log, etc
    if dataDir is None:
        dataDir = _thisDir
    filename = u'data_%s/%s_%s/%s_%s_%s_%s' % (expInfo['condition'],expInfo['participant_1'],expInfo['participant_2'],expInfo['participant_1'],expInfo['participant_2'],expName, expInfo['date'])
    # make sure filename is relative to dataDir
    if os.path.isabs(filename):
        dataDir = os.path.commonprefix([dataDir, filename])
        filename = os.path.relpath(filename, dataDir)
    
    # an ExperimentHandler isn't essential but helps with data saving
    thisExp = data.ExperimentHandler(
        name=expName, version='',
        extraInfo=expInfo, runtimeInfo=None,
        originPath='E:\\Nextcloud\\Program\\BMC.py',
        savePickle=True, saveWideText=False,
        dataFileName=dataDir + os.sep + filename, sortColumns='time'
    )
    thisExp.setPriority('thisRow.t', priority.CRITICAL)
    thisExp.setPriority('expName', priority.LOW)
    # return experiment handler
    return thisExp


def setupLogging(filename):
    """
    Setup a log file and tell it what level to log at.
    
    Parameters
    ==========
    filename : str or pathlib.Path
        Filename to save log file and data files as, doesn't need an extension.
    
    Returns
    ==========
    psychopy.logging.LogFile
        Text stream to receive inputs from the logging system.
    """
    # set how much information should be printed to the console / app
    if PILOTING:
        logging.console.setLevel(
            prefs.piloting['pilotConsoleLoggingLevel']
        )
    else:
        logging.console.setLevel('warning')
    # save a log file for detail verbose info
    logFile = logging.LogFile(filename+'.log')
    if PILOTING:
        logFile.setLevel(
            prefs.piloting['pilotLoggingLevel']
        )
    else:
        logFile.setLevel(
            logging.getLevel('info')
        )
    
    return logFile


def setupWindow(expInfo=None, win=None):
    """
    Setup the Window
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    win : psychopy.visual.Window
        Window to setup - leave as None to create a new window.
    
    Returns
    ==========
    psychopy.visual.Window
        Window in which to run this experiment.
    """
    if PILOTING:
        logging.debug('Fullscreen settings ignored as running in pilot mode.')
    
    if win is None:
        # if not given a window to setup, make one
        win = visual.Window(
            size=_winSize, fullscr=_fullScr, screen=1,
            winType='pyglet', allowGUI=False, allowStencil=False,
            monitor='MacBook', color=[0,0,0], colorSpace='rgb',
            backgroundImage='', backgroundFit='none',
            blendMode='avg', useFBO=True,
            units='height',
            checkTiming=False  # we're going to do this ourselves in a moment
        )
    else:
        # if we have a window, just set the attributes which are safe to set
        win.color = [0,0,0]
        win.colorSpace = 'rgb'
        win.backgroundImage = ''
        win.backgroundFit = 'none'
        win.units = 'height'
    if expInfo is not None:
        # get/measure frame rate if not already in expInfo
        if win._monitorFrameRate is None:
            win._monitorFrameRate = win.getActualFrameRate(infoMsg='Attempting to measure frame rate of screen, please wait...')
        expInfo['frameRate'] = win._monitorFrameRate
    win.hideMessage()
    # show a visual indicator if we're in piloting mode
    if PILOTING and prefs.piloting['showPilotingIndicator']:
        win.showPilotingIndicator()
    
    return win


def setupDevices(expInfo, thisExp, win):
    """
    Setup whatever devices are available (mouse, keyboard, speaker, eyetracker, etc.) and add them to 
    the device manager (deviceManager)
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window in which to run this experiment.
    Returns
    ==========
    bool
        True if completed successfully.
    """
    # --- Setup input devices ---
    ioConfig = {}
    
    # Setup iohub keyboard
    ioConfig['Keyboard'] = dict(use_keymap='psychopy')
    
    # Setup iohub experiment
    ioConfig['Experiment'] = dict(filename=thisExp.dataFileName)
    
    # Start ioHub server
    ioServer = io.launchHubServer(window=win, **ioConfig)
    
    # store ioServer object in the device manager
    deviceManager.ioServer = ioServer
    
    # create a default keyboard (e.g. to check for escape)
    if deviceManager.getDevice('defaultKeyboard') is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='iohub'
        )
    if deviceManager.getDevice('key_resp_13') is None:
        # initialise key_resp_13
        key_resp_13 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_13',
        )
    if deviceManager.getDevice('key_resp_5') is None:
        # initialise key_resp_5
        key_resp_5 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_5',
        )
    if deviceManager.getDevice('key_resp_10') is None:
        # initialise key_resp_10
        key_resp_10 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_10',
        )
    if deviceManager.getDevice('key_resp') is None:
        # initialise key_resp
        key_resp = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp',
        )
    if deviceManager.getDevice('key_resp_11') is None:
        # initialise key_resp_11
        key_resp_11 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_11',
        )
    if deviceManager.getDevice('key_resp_2') is None:
        # initialise key_resp_2
        key_resp_2 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_2',
        )
    if deviceManager.getDevice('key_resp_6') is None:
        # initialise key_resp_6
        key_resp_6 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_6',
        )
    if deviceManager.getDevice('key_resp_4') is None:
        # initialise key_resp_4
        key_resp_4 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_4',
        )
    if deviceManager.getDevice('key_resp_8') is None:
        # initialise key_resp_8
        key_resp_8 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_8',
        )
    if deviceManager.getDevice('key_resp_9') is None:
        # initialise key_resp_9
        key_resp_9 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_9',
        )
    if deviceManager.getDevice('key_resp_3') is None:
        # initialise key_resp_3
        key_resp_3 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_3',
        )
    if deviceManager.getDevice('key_resp_12') is None:
        # initialise key_resp_12
        key_resp_12 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_12',
        )
    if deviceManager.getDevice('key_resp_7') is None:
        # initialise key_resp_7
        key_resp_7 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_7',
        )
    # return True if completed successfully
    return True

def pauseExperiment(thisExp, win=None, timers=[], playbackComponents=[]):
    """
    Pause this experiment, preventing the flow from advancing to the next routine until resumed.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    timers : list, tuple
        List of timers to reset once pausing is finished.
    playbackComponents : list, tuple
        List of any components with a `pause` method which need to be paused.
    """
    # if we are not paused, do nothing
    if thisExp.status != PAUSED:
        return
    
    # start a timer to figure out how long we're paused for
    pauseTimer = core.Clock()
    # pause any playback components
    for comp in playbackComponents:
        comp.pause()
    # make sure we have a keyboard
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        defaultKeyboard = deviceManager.addKeyboard(
            deviceClass='keyboard',
            deviceName='defaultKeyboard',
            backend='ioHub',
        )
    # run a while loop while we wait to unpause
    while thisExp.status == PAUSED:
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=['escape']):
            endExperiment(thisExp, win=win)
        # sleep 1ms so other threads can execute
        clock.time.sleep(0.001)
    # if stop was requested while paused, quit
    if thisExp.status == FINISHED:
        endExperiment(thisExp, win=win)
    # resume any playback components
    for comp in playbackComponents:
        comp.play()
    # reset any timers
    for timer in timers:
        timer.addTime(-pauseTimer.getTime())


def run(expInfo, thisExp, win, globalClock=None, thisSession=None):
    """
    Run the experiment flow.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    psychopy.visual.Window
        Window in which to run this experiment.
    globalClock : psychopy.core.clock.Clock or None
        Clock to get global time from - supply None to make a new one.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    # mark experiment as started
    thisExp.status = STARTED
    # make sure window is set to foreground to prevent losing focus
    win.winHandle.activate()
    # make sure variables created by exec are available globally
    exec = environmenttools.setExecEnvironment(globals())
    # get device handles from dict of input devices
    ioServer = deviceManager.ioServer
    # get/create a default keyboard (e.g. to check for escape)
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='ioHub'
        )
    eyetracker = deviceManager.getDevice('eyetracker')
    # make sure we're running in the directory for this experiment
    os.chdir(_thisDir)
    # get filename from ExperimentHandler for convenience
    filename = thisExp.dataFileName
    frameTolerance = 0.001  # how close to onset before 'same' frame
    endExpNow = False  # flag for 'escape' or other condition => quit the exp
    # get frame duration from frame rate in expInfo
    if 'frameRate' in expInfo and expInfo['frameRate'] is not None:
        frameDur = 1.0 / round(expInfo['frameRate'])
    else:
        frameDur = 1.0 / 60.0  # could not measure, so guess
    
    # Start Code - component code to be run after the window creation
    
    # --- Initialize components for Routine "Extrinsic_calibration_measurement" ---
    text_4 = visual.TextStim(win=win, name='text_4',
        text='Press "Space" to start recording extrinsic calibration files.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_13 = keyboard.Keyboard(deviceName='key_resp_13')
    # Run 'Begin Experiment' code from code_14
    def shuffle_excel_rows(input_file, output_file, sheet_name=None):
        # Check if the output file already exists
        if os.path.exists(output_file):
            print(f"Error: The output file '{output_file}' already exists. Please choose a different name.")
            return
        # Load the workbook
        wb = openpyxl.load_workbook(input_file)
        
        # Select the sheet (use the active sheet if none specified)
        if sheet_name:
            sheet = wb[sheet_name]
        else:
            sheet = wb.active
        
        # Get all rows as a list (excluding the header)
        rows = list(sheet.iter_rows(min_row=2, values_only=True))
        
        # Shuffle the rows
        random.shuffle(rows)
        
        # Clear the existing rows (excluding the header)
        for row in sheet[sheet.min_row + 1:sheet.max_row]:
            sheet.delete_rows(row[0].row)
        
        # Write the shuffled rows back to the sheet
        for row_values in rows:
            sheet.append(row_values)
        
        # Save the workbook
        wb.save(output_file)
        print(f"Shuffled rows saved to {output_file}")
    
    
    
    
    condition_dir = os.path.join(_thisDir, f"data_{expInfo['condition']}")
    if not os.path.exists(condition_dir):
        os.makedirs(condition_dir)
        
    # Create the participant pair folder if it doesn't exist
    participant_dir = os.path.join(condition_dir, f"{expInfo['participant_1']}_{expInfo['participant_2']}")
    if not os.path.exists(participant_dir):
        os.makedirs(participant_dir)
    
    input_file = "Demo_Stimuli.xlsx"
    
    if (expInfo['condition']=="condition_pair_with_board"):
        output_file = u'data_condition_pair_with_board/%s_%s/%s_%s_%s' % (expInfo['participant_1'],expInfo['participant_2'],expInfo['participant_1'],expInfo['participant_2'],"stimuli.xlsx")
        hw_output_file = u'data_condition_pair_with_board/%s_%s/%s_%s_%s' % (expInfo['participant_1'],expInfo['participant_2'],expInfo['participant_1'],expInfo['participant_2'],"h_w_infor.csv")
        p1_board_condition = ["standing on the ground","standing on the wobbleboard"]
        p2_board_condition  = ["standing on the ground","standing on the wobbleboard"]
    
    else:
        output_file = u'data_condition_pair_no_board/%s_%s/%s_%s_%s' % (expInfo['participant_1'],expInfo['participant_2'],expInfo['participant_1'],expInfo['participant_2'],"stimuli.xlsx")
        hw_output_file = u'data_condition_pair_no_board/%s_%s/%s_%s_%s' % (expInfo['participant_1'],expInfo['participant_2'],expInfo['participant_1'],expInfo['participant_2'],"h_w_infor.csv")
        p1_board_condition = ["standing on the ground","sidestepping"]
        p2_board_condition  = ["standing on the ground","sidestepping"]
    
    random.shuffle(p1_board_condition)
    random.shuffle(p1_board_condition)
    expInfo['p1_board_condition'] = p1_board_condition
    expInfo['p2_board_condition'] = p2_board_condition
    print(p1_board_condition)
    print(p2_board_condition)
    
    shuffle_excel_rows(input_file, output_file)
    #store_height_weight(expInfo['p1_height'],expInfo['p1_weight'],expInfo['p2_height'],expInfo['p2_weight'],hw_output_file)
    
    ### Initiate tools
    recorder = CameraRecorder()
    recorder.set_participant_ids(expInfo['participant_1'],expInfo['participant_2'],expInfo['condition'])
    recorder_thread = threading.Thread(target=recorder.run)
    recorder_thread.start()
    mic = Microphone()
    mic.set_participant_ids(expInfo['participant_1'],expInfo['participant_2'],1,expInfo['condition'])
    #mic_p2 = Microphone("nano")
    #mic_p2.set_participant_ids(expInfo['participant_1'],expInfo['participant_2'],2)
    
    display = WordsDisplay()
    display.start_in_thread()
    
    
    # --- Initialize components for Routine "calibration_p1" ---
    image = visual.ImageStim(
        win=win,
        name='image', 
        image='image.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(0.8, 0.45),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=0.0)
    text = visual.TextStim(win=win, name='text',
        text='Please copy the  body position of the person in the image by extending your arms horizontally. \n\nPlease ask your partner to copy you.',
        font='Arial',
        units='norm', pos=(0, 0.8), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    key_resp_5 = keyboard.Keyboard(deviceName='key_resp_5')
    
    # --- Initialize components for Routine "preperation_before" ---
    Preparation_text_2 = visual.TextStim(win=win, name='Preparation_text_2',
        text='You have completed the calibration successfully.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_10 = keyboard.Keyboard(deviceName='key_resp_10')
    
    # --- Initialize components for Routine "first_introduction" ---
    first_introduction_text = visual.TextStim(win=win, name='first_introduction_text',
        text='You will now be the clue-giver and your partner will be the guesser. As the clue-giver, you will see a target word displayed in black, along with five taboo words below it in white. Your task is to get your partner to guess the target word within 60 seconds. You may describe the target word using speech, but you cannot say the target word or the taboo words. You may also use hand gestures and body language in your description. \n\nYou will start with two practice trials. Please inform the experimenter when you are ready.\n',
        font='Arial',
        units='norm', pos=(0, 0), draggable=False, height=0.06, wrapWidth=1.8, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp = keyboard.Keyboard(deviceName='key_resp')
    
    # --- Initialize components for Routine "practice_block_instruction" ---
    key_resp_11 = keyboard.Keyboard(deviceName='key_resp_11')
    text_2 = visual.TextStim(win=win, name='text_2',
        text='Any text\n\nincluding line breaks',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    
    # --- Initialize components for Routine "trial_block" ---
    target_word_text = visual.TextStim(win=win, name='target_word_text',
        text='',
        font='Arial',
        pos=(0, 0.3), draggable=False, height=0.13, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    taboo_1_text = visual.TextStim(win=win, name='taboo_1_text',
        text='',
        font='Arial',
        pos=(-0.5, 0), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color=[1.0000, 1.0000, 1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    taboo_2_text = visual.TextStim(win=win, name='taboo_2_text',
        text='',
        font='Arial',
        pos=(0.5, 0), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    taboo_3_text = visual.TextStim(win=win, name='taboo_3_text',
        text='',
        font='Arial',
        pos=(-0.6, -0.2), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    taboo_4_text = visual.TextStim(win=win, name='taboo_4_text',
        text='',
        font='Arial',
        pos=(0, -0.2), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    taboo_5_text = visual.TextStim(win=win, name='taboo_5_text',
        text='',
        font='Arial',
        pos=(0.6, -0.2), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    key_resp_2 = keyboard.Keyboard(deviceName='key_resp_2')
    # Set experiment start values for variable component var1
    var1 = ''
    var1Container = []
    
    # --- Initialize components for Routine "preparation" ---
    Preparation_text = visual.TextStim(win=win, name='Preparation_text',
        text='You have completed this trial. The next trial will begin shortly.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_6 = keyboard.Keyboard(deviceName='key_resp_6')
    
    # --- Initialize components for Routine "swap_role" ---
    swap_role_text = visual.TextStim(win=win, name='swap_role_text',
        text="You have finished your trials. Now, please follow the experimenter's instructions to switch roles and positions with your partner.",
        font='Arial',
        pos=(0, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_4 = keyboard.Keyboard(deviceName='key_resp_4')
    
    # --- Initialize components for Routine "calibration_p2" ---
    image2 = visual.ImageStim(
        win=win,
        name='image2', 
        image='image.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(0.8, 0.45),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=0.0)
    calibration_p2_text = visual.TextStim(win=win, name='calibration_p2_text',
        text='Please copy the  body position of the person in the image by extending your arms horizontally.\n\nPlease ask your partner to copy you.',
        font='Arial',
        units='norm', pos=(0, 0.8), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    key_resp_8 = keyboard.Keyboard(deviceName='key_resp_8')
    
    # --- Initialize components for Routine "practice_block_instruction" ---
    key_resp_11 = keyboard.Keyboard(deviceName='key_resp_11')
    text_2 = visual.TextStim(win=win, name='text_2',
        text='Any text\n\nincluding line breaks',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    
    # --- Initialize components for Routine "trial_block_p2" ---
    target_word_text_2 = visual.TextStim(win=win, name='target_word_text_2',
        text='',
        font='Arial',
        pos=(0, 0.3), draggable=False, height=0.15, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    taboo_1_text_2 = visual.TextStim(win=win, name='taboo_1_text_2',
        text='',
        font='Arial',
        pos=(-0.5, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    taboo_2_text_2 = visual.TextStim(win=win, name='taboo_2_text_2',
        text='',
        font='Arial',
        pos=(0.5, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    taboo_3_text_2 = visual.TextStim(win=win, name='taboo_3_text_2',
        text='',
        font='Arial',
        pos=(-0.6, -0.2), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    taboo_4_text_2 = visual.TextStim(win=win, name='taboo_4_text_2',
        text='',
        font='Arial',
        pos=(0, -0.2), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    taboo_5_text_2 = visual.TextStim(win=win, name='taboo_5_text_2',
        text='',
        font='Arial',
        pos=(0.6, -0.2), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    key_resp_9 = keyboard.Keyboard(deviceName='key_resp_9')
    # Set experiment start values for variable component var1_2
    var1_2 = ''
    var1_2Container = []
    
    # --- Initialize components for Routine "preparation" ---
    Preparation_text = visual.TextStim(win=win, name='Preparation_text',
        text='You have completed this trial. The next trial will begin shortly.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_6 = keyboard.Keyboard(deviceName='key_resp_6')
    
    # --- Initialize components for Routine "swap_role" ---
    swap_role_text = visual.TextStim(win=win, name='swap_role_text',
        text="You have finished your trials. Now, please follow the experimenter's instructions to switch roles and positions with your partner.",
        font='Arial',
        pos=(0, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_4 = keyboard.Keyboard(deviceName='key_resp_4')
    
    # --- Initialize components for Routine "Introduction_before_main" ---
    introduction_before_main = visual.TextStim(win=win, name='introduction_before_main',
        text='The experimental trials will begin shortly. There will be four rounds in total, each with ten unique target words. Each round will be played either on the ground or on a wobble board. When using the wobble board, please try to maintain your balance. If you find this difficult, you may step off and on the board again to regain your balance.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.04, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_3 = keyboard.Keyboard(deviceName='key_resp_3')
    
    # --- Initialize components for Routine "Condition_Instruction" ---
    text_3 = visual.TextStim(win=win, name='text_3',
        text='Please complete this round while standing on the wobbleboard.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_12 = keyboard.Keyboard(deviceName='key_resp_12')
    
    # --- Initialize components for Routine "trial_block" ---
    target_word_text = visual.TextStim(win=win, name='target_word_text',
        text='',
        font='Arial',
        pos=(0, 0.3), draggable=False, height=0.13, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    taboo_1_text = visual.TextStim(win=win, name='taboo_1_text',
        text='',
        font='Arial',
        pos=(-0.5, 0), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color=[1.0000, 1.0000, 1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    taboo_2_text = visual.TextStim(win=win, name='taboo_2_text',
        text='',
        font='Arial',
        pos=(0.5, 0), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    taboo_3_text = visual.TextStim(win=win, name='taboo_3_text',
        text='',
        font='Arial',
        pos=(-0.6, -0.2), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    taboo_4_text = visual.TextStim(win=win, name='taboo_4_text',
        text='',
        font='Arial',
        pos=(0, -0.2), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    taboo_5_text = visual.TextStim(win=win, name='taboo_5_text',
        text='',
        font='Arial',
        pos=(0.6, -0.2), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    key_resp_2 = keyboard.Keyboard(deviceName='key_resp_2')
    # Set experiment start values for variable component var1
    var1 = ''
    var1Container = []
    
    # --- Initialize components for Routine "preparation" ---
    Preparation_text = visual.TextStim(win=win, name='Preparation_text',
        text='You have completed this trial. The next trial will begin shortly.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_6 = keyboard.Keyboard(deviceName='key_resp_6')
    
    # --- Initialize components for Routine "swap_role" ---
    swap_role_text = visual.TextStim(win=win, name='swap_role_text',
        text="You have finished your trials. Now, please follow the experimenter's instructions to switch roles and positions with your partner.",
        font='Arial',
        pos=(0, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_4 = keyboard.Keyboard(deviceName='key_resp_4')
    
    # --- Initialize components for Routine "Condition_Instruction" ---
    text_3 = visual.TextStim(win=win, name='text_3',
        text='Please complete this round while standing on the wobbleboard.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_12 = keyboard.Keyboard(deviceName='key_resp_12')
    
    # --- Initialize components for Routine "trial_block_p2" ---
    target_word_text_2 = visual.TextStim(win=win, name='target_word_text_2',
        text='',
        font='Arial',
        pos=(0, 0.3), draggable=False, height=0.15, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    taboo_1_text_2 = visual.TextStim(win=win, name='taboo_1_text_2',
        text='',
        font='Arial',
        pos=(-0.5, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    taboo_2_text_2 = visual.TextStim(win=win, name='taboo_2_text_2',
        text='',
        font='Arial',
        pos=(0.5, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    taboo_3_text_2 = visual.TextStim(win=win, name='taboo_3_text_2',
        text='',
        font='Arial',
        pos=(-0.6, -0.2), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    taboo_4_text_2 = visual.TextStim(win=win, name='taboo_4_text_2',
        text='',
        font='Arial',
        pos=(0, -0.2), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    taboo_5_text_2 = visual.TextStim(win=win, name='taboo_5_text_2',
        text='',
        font='Arial',
        pos=(0.6, -0.2), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    key_resp_9 = keyboard.Keyboard(deviceName='key_resp_9')
    # Set experiment start values for variable component var1_2
    var1_2 = ''
    var1_2Container = []
    
    # --- Initialize components for Routine "preparation" ---
    Preparation_text = visual.TextStim(win=win, name='Preparation_text',
        text='You have completed this trial. The next trial will begin shortly.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_6 = keyboard.Keyboard(deviceName='key_resp_6')
    
    # --- Initialize components for Routine "swap_role" ---
    swap_role_text = visual.TextStim(win=win, name='swap_role_text',
        text="You have finished your trials. Now, please follow the experimenter's instructions to switch roles and positions with your partner.",
        font='Arial',
        pos=(0, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_4 = keyboard.Keyboard(deviceName='key_resp_4')
    
    # --- Initialize components for Routine "Condition_Instruction" ---
    text_3 = visual.TextStim(win=win, name='text_3',
        text='Please complete this round while standing on the wobbleboard.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_12 = keyboard.Keyboard(deviceName='key_resp_12')
    
    # --- Initialize components for Routine "trial_block" ---
    target_word_text = visual.TextStim(win=win, name='target_word_text',
        text='',
        font='Arial',
        pos=(0, 0.3), draggable=False, height=0.13, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    taboo_1_text = visual.TextStim(win=win, name='taboo_1_text',
        text='',
        font='Arial',
        pos=(-0.5, 0), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color=[1.0000, 1.0000, 1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    taboo_2_text = visual.TextStim(win=win, name='taboo_2_text',
        text='',
        font='Arial',
        pos=(0.5, 0), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    taboo_3_text = visual.TextStim(win=win, name='taboo_3_text',
        text='',
        font='Arial',
        pos=(-0.6, -0.2), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    taboo_4_text = visual.TextStim(win=win, name='taboo_4_text',
        text='',
        font='Arial',
        pos=(0, -0.2), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    taboo_5_text = visual.TextStim(win=win, name='taboo_5_text',
        text='',
        font='Arial',
        pos=(0.6, -0.2), draggable=False, height=0.08, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    key_resp_2 = keyboard.Keyboard(deviceName='key_resp_2')
    # Set experiment start values for variable component var1
    var1 = ''
    var1Container = []
    
    # --- Initialize components for Routine "preparation" ---
    Preparation_text = visual.TextStim(win=win, name='Preparation_text',
        text='You have completed this trial. The next trial will begin shortly.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_6 = keyboard.Keyboard(deviceName='key_resp_6')
    
    # --- Initialize components for Routine "swap_role" ---
    swap_role_text = visual.TextStim(win=win, name='swap_role_text',
        text="You have finished your trials. Now, please follow the experimenter's instructions to switch roles and positions with your partner.",
        font='Arial',
        pos=(0, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_4 = keyboard.Keyboard(deviceName='key_resp_4')
    
    # --- Initialize components for Routine "Condition_Instruction" ---
    text_3 = visual.TextStim(win=win, name='text_3',
        text='Please complete this round while standing on the wobbleboard.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_12 = keyboard.Keyboard(deviceName='key_resp_12')
    
    # --- Initialize components for Routine "trial_block_p2" ---
    target_word_text_2 = visual.TextStim(win=win, name='target_word_text_2',
        text='',
        font='Arial',
        pos=(0, 0.3), draggable=False, height=0.15, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    taboo_1_text_2 = visual.TextStim(win=win, name='taboo_1_text_2',
        text='',
        font='Arial',
        pos=(-0.5, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    taboo_2_text_2 = visual.TextStim(win=win, name='taboo_2_text_2',
        text='',
        font='Arial',
        pos=(0.5, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    taboo_3_text_2 = visual.TextStim(win=win, name='taboo_3_text_2',
        text='',
        font='Arial',
        pos=(-0.6, -0.2), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    taboo_4_text_2 = visual.TextStim(win=win, name='taboo_4_text_2',
        text='',
        font='Arial',
        pos=(0, -0.2), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    taboo_5_text_2 = visual.TextStim(win=win, name='taboo_5_text_2',
        text='',
        font='Arial',
        pos=(0.6, -0.2), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    key_resp_9 = keyboard.Keyboard(deviceName='key_resp_9')
    # Set experiment start values for variable component var1_2
    var1_2 = ''
    var1_2Container = []
    
    # --- Initialize components for Routine "preparation" ---
    Preparation_text = visual.TextStim(win=win, name='Preparation_text',
        text='You have completed this trial. The next trial will begin shortly.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_6 = keyboard.Keyboard(deviceName='key_resp_6')
    
    # --- Initialize components for Routine "End" ---
    end_text = visual.TextStim(win=win, name='end_text',
        text="The experiment is now finished. Thank you for your participation. Please follow the experimenter's instructions.",
        font='Arial',
        pos=(0, 0), draggable=False, height=0.07, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_7 = keyboard.Keyboard(deviceName='key_resp_7')
    
    # create some handy timers
    
    # global clock to track the time since experiment started
    if globalClock is None:
        # create a clock if not given one
        globalClock = core.Clock()
    if isinstance(globalClock, str):
        # if given a string, make a clock accoridng to it
        if globalClock == 'float':
            # get timestamps as a simple value
            globalClock = core.Clock(format='float')
        elif globalClock == 'iso':
            # get timestamps in ISO format
            globalClock = core.Clock(format='%Y-%m-%d_%H:%M:%S.%f%z')
        else:
            # get timestamps in a custom format
            globalClock = core.Clock(format=globalClock)
    if ioServer is not None:
        ioServer.syncClock(globalClock)
    logging.setDefaultClock(globalClock)
    # routine timer to track time remaining of each (possibly non-slip) routine
    routineTimer = core.Clock()
    win.flip()  # flip window to reset last flip timer
    # store the exact time the global clock started
    expInfo['expStart'] = data.getDateStr(
        format='%Y-%m-%d %Hh%M.%S.%f %z', fractionalSecondDigits=6
    )
    
    # --- Prepare to start Routine "Extrinsic_calibration_measurement" ---
    # create an object to store info about Routine Extrinsic_calibration_measurement
    Extrinsic_calibration_measurement = data.Routine(
        name='Extrinsic_calibration_measurement',
        components=[text_4, key_resp_13],
    )
    Extrinsic_calibration_measurement.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_13
    key_resp_13.keys = []
    key_resp_13.rt = []
    _key_resp_13_allKeys = []
    # Run 'Begin Routine' code from code_14
    total_trial_number = 0
    recorder.set_routine_info(total_trial_number)
    
    recorder.start_recording("p1")
    
    # store start times for Extrinsic_calibration_measurement
    Extrinsic_calibration_measurement.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Extrinsic_calibration_measurement.tStart = globalClock.getTime(format='float')
    Extrinsic_calibration_measurement.status = STARTED
    thisExp.addData('Extrinsic_calibration_measurement.started', Extrinsic_calibration_measurement.tStart)
    Extrinsic_calibration_measurement.maxDuration = 5
    # keep track of which components have finished
    Extrinsic_calibration_measurementComponents = Extrinsic_calibration_measurement.components
    for thisComponent in Extrinsic_calibration_measurement.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "Extrinsic_calibration_measurement" ---
    Extrinsic_calibration_measurement.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        # is it time to end the Routine? (based on local clock)
        if tThisFlip > Extrinsic_calibration_measurement.maxDuration-frameTolerance:
            Extrinsic_calibration_measurement.maxDurationReached = True
            continueRoutine = False
        
        # *text_4* updates
        
        # if text_4 is starting this frame...
        if text_4.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text_4.frameNStart = frameN  # exact frame index
            text_4.tStart = t  # local t and not account for scr refresh
            text_4.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text_4, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text_4.started')
            # update status
            text_4.status = STARTED
            text_4.setAutoDraw(True)
        
        # if text_4 is active this frame...
        if text_4.status == STARTED:
            # update params
            pass
        
        # *key_resp_13* updates
        waitOnFlip = False
        
        # if key_resp_13 is starting this frame...
        if key_resp_13.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_13.frameNStart = frameN  # exact frame index
            key_resp_13.tStart = t  # local t and not account for scr refresh
            key_resp_13.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_13, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_13.started')
            # update status
            key_resp_13.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_13.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_13.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_13.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_13.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_13_allKeys.extend(theseKeys)
            if len(_key_resp_13_allKeys):
                key_resp_13.keys = _key_resp_13_allKeys[-1].name  # just the last key pressed
                key_resp_13.rt = _key_resp_13_allKeys[-1].rt
                key_resp_13.duration = _key_resp_13_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            Extrinsic_calibration_measurement.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Extrinsic_calibration_measurement.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "Extrinsic_calibration_measurement" ---
    for thisComponent in Extrinsic_calibration_measurement.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Extrinsic_calibration_measurement
    Extrinsic_calibration_measurement.tStop = globalClock.getTime(format='float')
    Extrinsic_calibration_measurement.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Extrinsic_calibration_measurement.stopped', Extrinsic_calibration_measurement.tStop)
    # check responses
    if key_resp_13.keys in ['', [], None]:  # No response was made
        key_resp_13.keys = None
    thisExp.addData('key_resp_13.keys',key_resp_13.keys)
    if key_resp_13.keys != None:  # we had a response
        thisExp.addData('key_resp_13.rt', key_resp_13.rt)
        thisExp.addData('key_resp_13.duration', key_resp_13.duration)
    # Run 'End Routine' code from code_14
    recorder.stop_recording()
    thisExp.nextEntry()
    # the Routine "Extrinsic_calibration_measurement" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "calibration_p1" ---
    # create an object to store info about Routine calibration_p1
    calibration_p1 = data.Routine(
        name='calibration_p1',
        components=[image, text, key_resp_5],
    )
    calibration_p1.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_5
    key_resp_5.keys = []
    key_resp_5.rt = []
    _key_resp_5_allKeys = []
    # Run 'Begin Routine' code from code_3
    total_trial_number = total_trial_number + 1
    recorder.set_routine_info(total_trial_number)
    
    recorder.start_recording("p1")
    display.set_paragraph(text.text)
    
    
    # store start times for calibration_p1
    calibration_p1.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    calibration_p1.tStart = globalClock.getTime(format='float')
    calibration_p1.status = STARTED
    thisExp.addData('calibration_p1.started', calibration_p1.tStart)
    calibration_p1.maxDuration = None
    # keep track of which components have finished
    calibration_p1Components = calibration_p1.components
    for thisComponent in calibration_p1.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "calibration_p1" ---
    calibration_p1.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *image* updates
        
        # if image is starting this frame...
        if image.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            image.frameNStart = frameN  # exact frame index
            image.tStart = t  # local t and not account for scr refresh
            image.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(image, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'image.started')
            # update status
            image.status = STARTED
            image.setAutoDraw(True)
        
        # if image is active this frame...
        if image.status == STARTED:
            # update params
            pass
        
        # *text* updates
        
        # if text is starting this frame...
        if text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text.frameNStart = frameN  # exact frame index
            text.tStart = t  # local t and not account for scr refresh
            text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text.started')
            # update status
            text.status = STARTED
            text.setAutoDraw(True)
        
        # if text is active this frame...
        if text.status == STARTED:
            # update params
            pass
        
        # *key_resp_5* updates
        waitOnFlip = False
        
        # if key_resp_5 is starting this frame...
        if key_resp_5.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_5.frameNStart = frameN  # exact frame index
            key_resp_5.tStart = t  # local t and not account for scr refresh
            key_resp_5.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_5, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_5.started')
            # update status
            key_resp_5.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_5.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_5.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_5.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_5.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_5_allKeys.extend(theseKeys)
            if len(_key_resp_5_allKeys):
                key_resp_5.keys = _key_resp_5_allKeys[-1].name  # just the last key pressed
                key_resp_5.rt = _key_resp_5_allKeys[-1].rt
                key_resp_5.duration = _key_resp_5_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            calibration_p1.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in calibration_p1.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "calibration_p1" ---
    for thisComponent in calibration_p1.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for calibration_p1
    calibration_p1.tStop = globalClock.getTime(format='float')
    calibration_p1.tStopRefresh = tThisFlipGlobal
    thisExp.addData('calibration_p1.stopped', calibration_p1.tStop)
    # check responses
    if key_resp_5.keys in ['', [], None]:  # No response was made
        key_resp_5.keys = None
    thisExp.addData('key_resp_5.keys',key_resp_5.keys)
    if key_resp_5.keys != None:  # we had a response
        thisExp.addData('key_resp_5.rt', key_resp_5.rt)
        thisExp.addData('key_resp_5.duration', key_resp_5.duration)
    # Run 'End Routine' code from code_3
    recorder.stop_recording()
    
    thisExp.nextEntry()
    # the Routine "calibration_p1" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "preperation_before" ---
    # create an object to store info about Routine preperation_before
    preperation_before = data.Routine(
        name='preperation_before',
        components=[Preparation_text_2, key_resp_10],
    )
    preperation_before.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_10
    key_resp_10.keys = []
    key_resp_10.rt = []
    _key_resp_10_allKeys = []
    # Run 'Begin Routine' code from code_9
    total_trial_number = total_trial_number + 1
    display.set_paragraph(Preparation_text_2.text)
    # store start times for preperation_before
    preperation_before.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    preperation_before.tStart = globalClock.getTime(format='float')
    preperation_before.status = STARTED
    thisExp.addData('preperation_before.started', preperation_before.tStart)
    preperation_before.maxDuration = None
    # keep track of which components have finished
    preperation_beforeComponents = preperation_before.components
    for thisComponent in preperation_before.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "preperation_before" ---
    preperation_before.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *Preparation_text_2* updates
        
        # if Preparation_text_2 is starting this frame...
        if Preparation_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            Preparation_text_2.frameNStart = frameN  # exact frame index
            Preparation_text_2.tStart = t  # local t and not account for scr refresh
            Preparation_text_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(Preparation_text_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'Preparation_text_2.started')
            # update status
            Preparation_text_2.status = STARTED
            Preparation_text_2.setAutoDraw(True)
        
        # if Preparation_text_2 is active this frame...
        if Preparation_text_2.status == STARTED:
            # update params
            pass
        
        # *key_resp_10* updates
        waitOnFlip = False
        
        # if key_resp_10 is starting this frame...
        if key_resp_10.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_10.frameNStart = frameN  # exact frame index
            key_resp_10.tStart = t  # local t and not account for scr refresh
            key_resp_10.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_10, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_10.started')
            # update status
            key_resp_10.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_10.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_10.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_10.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_10.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_10_allKeys.extend(theseKeys)
            if len(_key_resp_10_allKeys):
                key_resp_10.keys = _key_resp_10_allKeys[-1].name  # just the last key pressed
                key_resp_10.rt = _key_resp_10_allKeys[-1].rt
                key_resp_10.duration = _key_resp_10_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            preperation_before.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in preperation_before.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "preperation_before" ---
    for thisComponent in preperation_before.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for preperation_before
    preperation_before.tStop = globalClock.getTime(format='float')
    preperation_before.tStopRefresh = tThisFlipGlobal
    thisExp.addData('preperation_before.stopped', preperation_before.tStop)
    # check responses
    if key_resp_10.keys in ['', [], None]:  # No response was made
        key_resp_10.keys = None
    thisExp.addData('key_resp_10.keys',key_resp_10.keys)
    if key_resp_10.keys != None:  # we had a response
        thisExp.addData('key_resp_10.rt', key_resp_10.rt)
        thisExp.addData('key_resp_10.duration', key_resp_10.duration)
    thisExp.nextEntry()
    # the Routine "preperation_before" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "first_introduction" ---
    # create an object to store info about Routine first_introduction
    first_introduction = data.Routine(
        name='first_introduction',
        components=[first_introduction_text, key_resp],
    )
    first_introduction.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp
    key_resp.keys = []
    key_resp.rt = []
    _key_resp_allKeys = []
    # Run 'Begin Routine' code from code
    total_trial_number = total_trial_number + 1
    display.set_paragraph(first_introduction_text.text)
    # store start times for first_introduction
    first_introduction.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    first_introduction.tStart = globalClock.getTime(format='float')
    first_introduction.status = STARTED
    thisExp.addData('first_introduction.started', first_introduction.tStart)
    first_introduction.maxDuration = None
    # keep track of which components have finished
    first_introductionComponents = first_introduction.components
    for thisComponent in first_introduction.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "first_introduction" ---
    first_introduction.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *first_introduction_text* updates
        
        # if first_introduction_text is starting this frame...
        if first_introduction_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            first_introduction_text.frameNStart = frameN  # exact frame index
            first_introduction_text.tStart = t  # local t and not account for scr refresh
            first_introduction_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(first_introduction_text, 'tStartRefresh')  # time at next scr refresh
            # update status
            first_introduction_text.status = STARTED
            first_introduction_text.setAutoDraw(True)
        
        # if first_introduction_text is active this frame...
        if first_introduction_text.status == STARTED:
            # update params
            pass
        
        # *key_resp* updates
        waitOnFlip = False
        
        # if key_resp is starting this frame...
        if key_resp.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp.frameNStart = frameN  # exact frame index
            key_resp.tStart = t  # local t and not account for scr refresh
            key_resp.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp.started')
            # update status
            key_resp.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp.status == STARTED and not waitOnFlip:
            theseKeys = key_resp.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_allKeys.extend(theseKeys)
            if len(_key_resp_allKeys):
                key_resp.keys = _key_resp_allKeys[-1].name  # just the last key pressed
                key_resp.rt = _key_resp_allKeys[-1].rt
                key_resp.duration = _key_resp_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            first_introduction.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in first_introduction.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "first_introduction" ---
    for thisComponent in first_introduction.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for first_introduction
    first_introduction.tStop = globalClock.getTime(format='float')
    first_introduction.tStopRefresh = tThisFlipGlobal
    thisExp.addData('first_introduction.stopped', first_introduction.tStop)
    # check responses
    if key_resp.keys in ['', [], None]:  # No response was made
        key_resp.keys = None
    thisExp.addData('key_resp.keys',key_resp.keys)
    if key_resp.keys != None:  # we had a response
        thisExp.addData('key_resp.rt', key_resp.rt)
        thisExp.addData('key_resp.duration', key_resp.duration)
    thisExp.nextEntry()
    # the Routine "first_introduction" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    practice_block_1 = data.TrialHandler2(
        name='practice_block_1',
        nReps=1.0, 
        method='sequential', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions(
        'Practice_Stimuli.xlsx', 
        selection='0:2'
    )
    , 
        seed=None, 
    )
    thisExp.addLoop(practice_block_1)  # add the loop to the experiment
    thisPractice_block_1 = practice_block_1.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisPractice_block_1.rgb)
    if thisPractice_block_1 != None:
        for paramName in thisPractice_block_1:
            globals()[paramName] = thisPractice_block_1[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    for thisPractice_block_1 in practice_block_1:
        currentLoop = practice_block_1
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisPractice_block_1.rgb)
        if thisPractice_block_1 != None:
            for paramName in thisPractice_block_1:
                globals()[paramName] = thisPractice_block_1[paramName]
        
        # --- Prepare to start Routine "practice_block_instruction" ---
        # create an object to store info about Routine practice_block_instruction
        practice_block_instruction = data.Routine(
            name='practice_block_instruction',
            components=[key_resp_11, text_2],
        )
        practice_block_instruction.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # create starting attributes for key_resp_11
        key_resp_11.keys = []
        key_resp_11.rt = []
        _key_resp_11_allKeys = []
        # Run 'Begin Routine' code from code_10
        if (expInfo['condition']=="condition_pair_with_board"):
            if (thisTrialN % 2 == 0): 
                text_2.text = "Please complete this trial while standing on the ground."
            else:
                text_2.text = "Please complete this trial while standing on the wobbleboard."
        else:
            if (thisTrialN % 2 == 0): 
                text_2.text = "Please complete this trial while standing on the ground."
            else:
                text_2.text = "Please complete this trial while performing sidestepping."
        
        display.set_paragraph(text_2.text)
        # store start times for practice_block_instruction
        practice_block_instruction.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        practice_block_instruction.tStart = globalClock.getTime(format='float')
        practice_block_instruction.status = STARTED
        thisExp.addData('practice_block_instruction.started', practice_block_instruction.tStart)
        practice_block_instruction.maxDuration = None
        # keep track of which components have finished
        practice_block_instructionComponents = practice_block_instruction.components
        for thisComponent in practice_block_instruction.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "practice_block_instruction" ---
        # if trial has changed, end Routine now
        if isinstance(practice_block_1, data.TrialHandler2) and thisPractice_block_1.thisN != practice_block_1.thisTrial.thisN:
            continueRoutine = False
        practice_block_instruction.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *key_resp_11* updates
            waitOnFlip = False
            
            # if key_resp_11 is starting this frame...
            if key_resp_11.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_11.frameNStart = frameN  # exact frame index
                key_resp_11.tStart = t  # local t and not account for scr refresh
                key_resp_11.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_11, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_11.started')
                # update status
                key_resp_11.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_11.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_11.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_11.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_11.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_11_allKeys.extend(theseKeys)
                if len(_key_resp_11_allKeys):
                    key_resp_11.keys = _key_resp_11_allKeys[-1].name  # just the last key pressed
                    key_resp_11.rt = _key_resp_11_allKeys[-1].rt
                    key_resp_11.duration = _key_resp_11_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # *text_2* updates
            
            # if text_2 is starting this frame...
            if text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                text_2.frameNStart = frameN  # exact frame index
                text_2.tStart = t  # local t and not account for scr refresh
                text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'text_2.started')
                # update status
                text_2.status = STARTED
                text_2.setAutoDraw(True)
            
            # if text_2 is active this frame...
            if text_2.status == STARTED:
                # update params
                pass
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                practice_block_instruction.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in practice_block_instruction.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "practice_block_instruction" ---
        for thisComponent in practice_block_instruction.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for practice_block_instruction
        practice_block_instruction.tStop = globalClock.getTime(format='float')
        practice_block_instruction.tStopRefresh = tThisFlipGlobal
        thisExp.addData('practice_block_instruction.stopped', practice_block_instruction.tStop)
        # check responses
        if key_resp_11.keys in ['', [], None]:  # No response was made
            key_resp_11.keys = None
        practice_block_1.addData('key_resp_11.keys',key_resp_11.keys)
        if key_resp_11.keys != None:  # we had a response
            practice_block_1.addData('key_resp_11.rt', key_resp_11.rt)
            practice_block_1.addData('key_resp_11.duration', key_resp_11.duration)
        # the Routine "practice_block_instruction" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "trial_block" ---
        # create an object to store info about Routine trial_block
        trial_block = data.Routine(
            name='trial_block',
            components=[target_word_text, taboo_1_text, taboo_2_text, taboo_3_text, taboo_4_text, taboo_5_text, key_resp_2],
        )
        trial_block.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        target_word_text.setText(target_word)
        taboo_1_text.setText(taboo_1)
        taboo_2_text.setText(taboo_2)
        taboo_3_text.setText(taboo_3)
        taboo_4_text.setText(taboo_4)
        taboo_5_text.setText(taboo_5)
        # create starting attributes for key_resp_2
        key_resp_2.keys = []
        key_resp_2.rt = []
        _key_resp_2_allKeys = []
        # Run 'Begin Routine' code from code_2
        total_trial_number = total_trial_number + 1
        recorder.set_routine_info(total_trial_number)
        mic.set_routine_info(total_trial_number)
        #mic_p2.set_routine_info(total_trial_number)
        recorder.start_recording("p1")
        recorder.clear_record_time()
        mic.start_recording_async()
        #mic_p2.start_recording_async()
        display.update_words(target_word_text.text, taboo_1_text.text, taboo_2_text.text, taboo_3_text.text, taboo_4_text.text, taboo_5_text.text)
        # store start times for trial_block
        trial_block.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        trial_block.tStart = globalClock.getTime(format='float')
        trial_block.status = STARTED
        thisExp.addData('trial_block.started', trial_block.tStart)
        trial_block.maxDuration = 70
        # keep track of which components have finished
        trial_blockComponents = trial_block.components
        for thisComponent in trial_block.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "trial_block" ---
        # if trial has changed, end Routine now
        if isinstance(practice_block_1, data.TrialHandler2) and thisPractice_block_1.thisN != practice_block_1.thisTrial.thisN:
            continueRoutine = False
        trial_block.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            # is it time to end the Routine? (based on local clock)
            if tThisFlip > trial_block.maxDuration-frameTolerance:
                trial_block.maxDurationReached = True
                continueRoutine = False
            
            # *target_word_text* updates
            
            # if target_word_text is starting this frame...
            if target_word_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                target_word_text.frameNStart = frameN  # exact frame index
                target_word_text.tStart = t  # local t and not account for scr refresh
                target_word_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(target_word_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'target_word_text.started')
                # update status
                target_word_text.status = STARTED
                target_word_text.setAutoDraw(True)
            
            # if target_word_text is active this frame...
            if target_word_text.status == STARTED:
                # update params
                pass
            
            # if target_word_text is stopping this frame...
            if target_word_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > target_word_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    target_word_text.tStop = t  # not accounting for scr refresh
                    target_word_text.tStopRefresh = tThisFlipGlobal  # on global time
                    target_word_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'target_word_text.stopped')
                    # update status
                    target_word_text.status = FINISHED
                    target_word_text.setAutoDraw(False)
            
            # *taboo_1_text* updates
            
            # if taboo_1_text is starting this frame...
            if taboo_1_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_1_text.frameNStart = frameN  # exact frame index
                taboo_1_text.tStart = t  # local t and not account for scr refresh
                taboo_1_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_1_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_1_text.started')
                # update status
                taboo_1_text.status = STARTED
                taboo_1_text.setAutoDraw(True)
            
            # if taboo_1_text is active this frame...
            if taboo_1_text.status == STARTED:
                # update params
                pass
            
            # if taboo_1_text is stopping this frame...
            if taboo_1_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_1_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_1_text.tStop = t  # not accounting for scr refresh
                    taboo_1_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_1_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_1_text.stopped')
                    # update status
                    taboo_1_text.status = FINISHED
                    taboo_1_text.setAutoDraw(False)
            
            # *taboo_2_text* updates
            
            # if taboo_2_text is starting this frame...
            if taboo_2_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_2_text.frameNStart = frameN  # exact frame index
                taboo_2_text.tStart = t  # local t and not account for scr refresh
                taboo_2_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_2_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_2_text.started')
                # update status
                taboo_2_text.status = STARTED
                taboo_2_text.setAutoDraw(True)
            
            # if taboo_2_text is active this frame...
            if taboo_2_text.status == STARTED:
                # update params
                pass
            
            # if taboo_2_text is stopping this frame...
            if taboo_2_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_2_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_2_text.tStop = t  # not accounting for scr refresh
                    taboo_2_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_2_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_2_text.stopped')
                    # update status
                    taboo_2_text.status = FINISHED
                    taboo_2_text.setAutoDraw(False)
            
            # *taboo_3_text* updates
            
            # if taboo_3_text is starting this frame...
            if taboo_3_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_3_text.frameNStart = frameN  # exact frame index
                taboo_3_text.tStart = t  # local t and not account for scr refresh
                taboo_3_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_3_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_3_text.started')
                # update status
                taboo_3_text.status = STARTED
                taboo_3_text.setAutoDraw(True)
            
            # if taboo_3_text is active this frame...
            if taboo_3_text.status == STARTED:
                # update params
                pass
            
            # if taboo_3_text is stopping this frame...
            if taboo_3_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_3_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_3_text.tStop = t  # not accounting for scr refresh
                    taboo_3_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_3_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_3_text.stopped')
                    # update status
                    taboo_3_text.status = FINISHED
                    taboo_3_text.setAutoDraw(False)
            
            # *taboo_4_text* updates
            
            # if taboo_4_text is starting this frame...
            if taboo_4_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_4_text.frameNStart = frameN  # exact frame index
                taboo_4_text.tStart = t  # local t and not account for scr refresh
                taboo_4_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_4_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_4_text.started')
                # update status
                taboo_4_text.status = STARTED
                taboo_4_text.setAutoDraw(True)
            
            # if taboo_4_text is active this frame...
            if taboo_4_text.status == STARTED:
                # update params
                pass
            
            # if taboo_4_text is stopping this frame...
            if taboo_4_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_4_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_4_text.tStop = t  # not accounting for scr refresh
                    taboo_4_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_4_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_4_text.stopped')
                    # update status
                    taboo_4_text.status = FINISHED
                    taboo_4_text.setAutoDraw(False)
            
            # *taboo_5_text* updates
            
            # if taboo_5_text is starting this frame...
            if taboo_5_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_5_text.frameNStart = frameN  # exact frame index
                taboo_5_text.tStart = t  # local t and not account for scr refresh
                taboo_5_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_5_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_5_text.started')
                # update status
                taboo_5_text.status = STARTED
                taboo_5_text.setAutoDraw(True)
            
            # if taboo_5_text is active this frame...
            if taboo_5_text.status == STARTED:
                # update params
                pass
            
            # if taboo_5_text is stopping this frame...
            if taboo_5_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_5_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_5_text.tStop = t  # not accounting for scr refresh
                    taboo_5_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_5_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_5_text.stopped')
                    # update status
                    taboo_5_text.status = FINISHED
                    taboo_5_text.setAutoDraw(False)
            
            # *key_resp_2* updates
            waitOnFlip = False
            
            # if key_resp_2 is starting this frame...
            if key_resp_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_2.frameNStart = frameN  # exact frame index
                key_resp_2.tStart = t  # local t and not account for scr refresh
                key_resp_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_2.started')
                # update status
                key_resp_2.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_2.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_2.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_2.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_2.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_2_allKeys.extend(theseKeys)
                if len(_key_resp_2_allKeys):
                    key_resp_2.keys = _key_resp_2_allKeys[-1].name  # just the last key pressed
                    key_resp_2.rt = _key_resp_2_allKeys[-1].rt
                    key_resp_2.duration = _key_resp_2_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                trial_block.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in trial_block.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "trial_block" ---
        for thisComponent in trial_block.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for trial_block
        trial_block.tStop = globalClock.getTime(format='float')
        trial_block.tStopRefresh = tThisFlipGlobal
        thisExp.addData('trial_block.stopped', trial_block.tStop)
        # check responses
        if key_resp_2.keys in ['', [], None]:  # No response was made
            key_resp_2.keys = None
        practice_block_1.addData('key_resp_2.keys',key_resp_2.keys)
        if key_resp_2.keys != None:  # we had a response
            practice_block_1.addData('key_resp_2.rt', key_resp_2.rt)
            practice_block_1.addData('key_resp_2.duration', key_resp_2.duration)
        # Run 'End Routine' code from code_2
        recorder.stop_recording()
        record_time_total = recorder.get_record_time()
        mic.stop_recording_async()
        #mic_p2.stop_recording_async()
        #time.sleep(3)
        
        
        # the Routine "trial_block" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "preparation" ---
        # create an object to store info about Routine preparation
        preparation = data.Routine(
            name='preparation',
            components=[Preparation_text, key_resp_6],
        )
        preparation.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # create starting attributes for key_resp_6
        key_resp_6.keys = []
        key_resp_6.rt = []
        _key_resp_6_allKeys = []
        # Run 'Begin Routine' code from code_6
        display.set_paragraph(Preparation_text.text)
        # store start times for preparation
        preparation.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        preparation.tStart = globalClock.getTime(format='float')
        preparation.status = STARTED
        thisExp.addData('preparation.started', preparation.tStart)
        preparation.maxDuration = None
        # keep track of which components have finished
        preparationComponents = preparation.components
        for thisComponent in preparation.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "preparation" ---
        # if trial has changed, end Routine now
        if isinstance(practice_block_1, data.TrialHandler2) and thisPractice_block_1.thisN != practice_block_1.thisTrial.thisN:
            continueRoutine = False
        preparation.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *Preparation_text* updates
            
            # if Preparation_text is starting this frame...
            if Preparation_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                Preparation_text.frameNStart = frameN  # exact frame index
                Preparation_text.tStart = t  # local t and not account for scr refresh
                Preparation_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Preparation_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'Preparation_text.started')
                # update status
                Preparation_text.status = STARTED
                Preparation_text.setAutoDraw(True)
            
            # if Preparation_text is active this frame...
            if Preparation_text.status == STARTED:
                # update params
                pass
            
            # *key_resp_6* updates
            waitOnFlip = False
            
            # if key_resp_6 is starting this frame...
            if key_resp_6.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_6.frameNStart = frameN  # exact frame index
                key_resp_6.tStart = t  # local t and not account for scr refresh
                key_resp_6.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_6, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_6.started')
                # update status
                key_resp_6.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_6.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_6.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_6.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_6.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_6_allKeys.extend(theseKeys)
                if len(_key_resp_6_allKeys):
                    key_resp_6.keys = _key_resp_6_allKeys[-1].name  # just the last key pressed
                    key_resp_6.rt = _key_resp_6_allKeys[-1].rt
                    key_resp_6.duration = _key_resp_6_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                preparation.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in preparation.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "preparation" ---
        for thisComponent in preparation.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for preparation
        preparation.tStop = globalClock.getTime(format='float')
        preparation.tStopRefresh = tThisFlipGlobal
        thisExp.addData('preparation.stopped', preparation.tStop)
        # check responses
        if key_resp_6.keys in ['', [], None]:  # No response was made
            key_resp_6.keys = None
        practice_block_1.addData('key_resp_6.keys',key_resp_6.keys)
        if key_resp_6.keys != None:  # we had a response
            practice_block_1.addData('key_resp_6.rt', key_resp_6.rt)
            practice_block_1.addData('key_resp_6.duration', key_resp_6.duration)
        # the Routine "preparation" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
    # completed 1.0 repeats of 'practice_block_1'
    
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    # get names of stimulus parameters
    if practice_block_1.trialList in ([], [None], None):
        params = []
    else:
        params = practice_block_1.trialList[0].keys()
    # save data for this loop
    practice_block_1.saveAsExcel(filename + '.xlsx', sheetName='practice_block_1',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])
    
    # --- Prepare to start Routine "swap_role" ---
    # create an object to store info about Routine swap_role
    swap_role = data.Routine(
        name='swap_role',
        components=[swap_role_text, key_resp_4],
    )
    swap_role.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_4
    key_resp_4.keys = []
    key_resp_4.rt = []
    _key_resp_4_allKeys = []
    # Run 'Begin Routine' code from code_7
    total_trial_number = total_trial_number + 1
    display.set_paragraph(swap_role_text.text)
    # store start times for swap_role
    swap_role.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    swap_role.tStart = globalClock.getTime(format='float')
    swap_role.status = STARTED
    thisExp.addData('swap_role.started', swap_role.tStart)
    swap_role.maxDuration = None
    # keep track of which components have finished
    swap_roleComponents = swap_role.components
    for thisComponent in swap_role.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "swap_role" ---
    swap_role.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *swap_role_text* updates
        
        # if swap_role_text is starting this frame...
        if swap_role_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            swap_role_text.frameNStart = frameN  # exact frame index
            swap_role_text.tStart = t  # local t and not account for scr refresh
            swap_role_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(swap_role_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'swap_role_text.started')
            # update status
            swap_role_text.status = STARTED
            swap_role_text.setAutoDraw(True)
        
        # if swap_role_text is active this frame...
        if swap_role_text.status == STARTED:
            # update params
            pass
        
        # *key_resp_4* updates
        waitOnFlip = False
        
        # if key_resp_4 is starting this frame...
        if key_resp_4.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_4.frameNStart = frameN  # exact frame index
            key_resp_4.tStart = t  # local t and not account for scr refresh
            key_resp_4.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_4, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_4.started')
            # update status
            key_resp_4.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_4.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_4.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_4.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_4.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_4_allKeys.extend(theseKeys)
            if len(_key_resp_4_allKeys):
                key_resp_4.keys = _key_resp_4_allKeys[-1].name  # just the last key pressed
                key_resp_4.rt = _key_resp_4_allKeys[-1].rt
                key_resp_4.duration = _key_resp_4_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            swap_role.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in swap_role.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "swap_role" ---
    for thisComponent in swap_role.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for swap_role
    swap_role.tStop = globalClock.getTime(format='float')
    swap_role.tStopRefresh = tThisFlipGlobal
    thisExp.addData('swap_role.stopped', swap_role.tStop)
    # check responses
    if key_resp_4.keys in ['', [], None]:  # No response was made
        key_resp_4.keys = None
    thisExp.addData('key_resp_4.keys',key_resp_4.keys)
    if key_resp_4.keys != None:  # we had a response
        thisExp.addData('key_resp_4.rt', key_resp_4.rt)
        thisExp.addData('key_resp_4.duration', key_resp_4.duration)
    thisExp.nextEntry()
    # the Routine "swap_role" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "calibration_p2" ---
    # create an object to store info about Routine calibration_p2
    calibration_p2 = data.Routine(
        name='calibration_p2',
        components=[image2, calibration_p2_text, key_resp_8],
    )
    calibration_p2.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_8
    key_resp_8.keys = []
    key_resp_8.rt = []
    _key_resp_8_allKeys = []
    # Run 'Begin Routine' code from code_8
    total_trial_number = total_trial_number + 1
    recorder.set_routine_info(total_trial_number)
    recorder.start_recording("p2")
    display.set_paragraph(calibration_p2_text.text)
    
    # store start times for calibration_p2
    calibration_p2.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    calibration_p2.tStart = globalClock.getTime(format='float')
    calibration_p2.status = STARTED
    thisExp.addData('calibration_p2.started', calibration_p2.tStart)
    calibration_p2.maxDuration = None
    # keep track of which components have finished
    calibration_p2Components = calibration_p2.components
    for thisComponent in calibration_p2.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "calibration_p2" ---
    calibration_p2.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *image2* updates
        
        # if image2 is starting this frame...
        if image2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            image2.frameNStart = frameN  # exact frame index
            image2.tStart = t  # local t and not account for scr refresh
            image2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(image2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'image2.started')
            # update status
            image2.status = STARTED
            image2.setAutoDraw(True)
        
        # if image2 is active this frame...
        if image2.status == STARTED:
            # update params
            pass
        
        # *calibration_p2_text* updates
        
        # if calibration_p2_text is starting this frame...
        if calibration_p2_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            calibration_p2_text.frameNStart = frameN  # exact frame index
            calibration_p2_text.tStart = t  # local t and not account for scr refresh
            calibration_p2_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(calibration_p2_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'calibration_p2_text.started')
            # update status
            calibration_p2_text.status = STARTED
            calibration_p2_text.setAutoDraw(True)
        
        # if calibration_p2_text is active this frame...
        if calibration_p2_text.status == STARTED:
            # update params
            pass
        
        # *key_resp_8* updates
        waitOnFlip = False
        
        # if key_resp_8 is starting this frame...
        if key_resp_8.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_8.frameNStart = frameN  # exact frame index
            key_resp_8.tStart = t  # local t and not account for scr refresh
            key_resp_8.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_8, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_8.started')
            # update status
            key_resp_8.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_8.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_8.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_8.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_8.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_8_allKeys.extend(theseKeys)
            if len(_key_resp_8_allKeys):
                key_resp_8.keys = _key_resp_8_allKeys[-1].name  # just the last key pressed
                key_resp_8.rt = _key_resp_8_allKeys[-1].rt
                key_resp_8.duration = _key_resp_8_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            calibration_p2.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in calibration_p2.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "calibration_p2" ---
    for thisComponent in calibration_p2.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for calibration_p2
    calibration_p2.tStop = globalClock.getTime(format='float')
    calibration_p2.tStopRefresh = tThisFlipGlobal
    thisExp.addData('calibration_p2.stopped', calibration_p2.tStop)
    # check responses
    if key_resp_8.keys in ['', [], None]:  # No response was made
        key_resp_8.keys = None
    thisExp.addData('key_resp_8.keys',key_resp_8.keys)
    if key_resp_8.keys != None:  # we had a response
        thisExp.addData('key_resp_8.rt', key_resp_8.rt)
        thisExp.addData('key_resp_8.duration', key_resp_8.duration)
    # Run 'End Routine' code from code_8
    recorder.stop_recording()
    
    thisExp.nextEntry()
    # the Routine "calibration_p2" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    practice_block_2 = data.TrialHandler2(
        name='practice_block_2',
        nReps=1.0, 
        method='random', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions(
        'Practice_Stimuli.xlsx', 
        selection='2:4'
    )
    , 
        seed=None, 
    )
    thisExp.addLoop(practice_block_2)  # add the loop to the experiment
    thisPractice_block_2 = practice_block_2.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisPractice_block_2.rgb)
    if thisPractice_block_2 != None:
        for paramName in thisPractice_block_2:
            globals()[paramName] = thisPractice_block_2[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    for thisPractice_block_2 in practice_block_2:
        currentLoop = practice_block_2
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisPractice_block_2.rgb)
        if thisPractice_block_2 != None:
            for paramName in thisPractice_block_2:
                globals()[paramName] = thisPractice_block_2[paramName]
        
        # --- Prepare to start Routine "practice_block_instruction" ---
        # create an object to store info about Routine practice_block_instruction
        practice_block_instruction = data.Routine(
            name='practice_block_instruction',
            components=[key_resp_11, text_2],
        )
        practice_block_instruction.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # create starting attributes for key_resp_11
        key_resp_11.keys = []
        key_resp_11.rt = []
        _key_resp_11_allKeys = []
        # Run 'Begin Routine' code from code_10
        if (expInfo['condition']=="condition_pair_with_board"):
            if (thisTrialN % 2 == 0): 
                text_2.text = "Please complete this trial while standing on the ground."
            else:
                text_2.text = "Please complete this trial while standing on the wobbleboard."
        else:
            if (thisTrialN % 2 == 0): 
                text_2.text = "Please complete this trial while standing on the ground."
            else:
                text_2.text = "Please complete this trial while performing sidestepping."
        
        display.set_paragraph(text_2.text)
        # store start times for practice_block_instruction
        practice_block_instruction.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        practice_block_instruction.tStart = globalClock.getTime(format='float')
        practice_block_instruction.status = STARTED
        thisExp.addData('practice_block_instruction.started', practice_block_instruction.tStart)
        practice_block_instruction.maxDuration = None
        # keep track of which components have finished
        practice_block_instructionComponents = practice_block_instruction.components
        for thisComponent in practice_block_instruction.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "practice_block_instruction" ---
        # if trial has changed, end Routine now
        if isinstance(practice_block_2, data.TrialHandler2) and thisPractice_block_2.thisN != practice_block_2.thisTrial.thisN:
            continueRoutine = False
        practice_block_instruction.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *key_resp_11* updates
            waitOnFlip = False
            
            # if key_resp_11 is starting this frame...
            if key_resp_11.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_11.frameNStart = frameN  # exact frame index
                key_resp_11.tStart = t  # local t and not account for scr refresh
                key_resp_11.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_11, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_11.started')
                # update status
                key_resp_11.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_11.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_11.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_11.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_11.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_11_allKeys.extend(theseKeys)
                if len(_key_resp_11_allKeys):
                    key_resp_11.keys = _key_resp_11_allKeys[-1].name  # just the last key pressed
                    key_resp_11.rt = _key_resp_11_allKeys[-1].rt
                    key_resp_11.duration = _key_resp_11_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # *text_2* updates
            
            # if text_2 is starting this frame...
            if text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                text_2.frameNStart = frameN  # exact frame index
                text_2.tStart = t  # local t and not account for scr refresh
                text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'text_2.started')
                # update status
                text_2.status = STARTED
                text_2.setAutoDraw(True)
            
            # if text_2 is active this frame...
            if text_2.status == STARTED:
                # update params
                pass
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                practice_block_instruction.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in practice_block_instruction.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "practice_block_instruction" ---
        for thisComponent in practice_block_instruction.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for practice_block_instruction
        practice_block_instruction.tStop = globalClock.getTime(format='float')
        practice_block_instruction.tStopRefresh = tThisFlipGlobal
        thisExp.addData('practice_block_instruction.stopped', practice_block_instruction.tStop)
        # check responses
        if key_resp_11.keys in ['', [], None]:  # No response was made
            key_resp_11.keys = None
        practice_block_2.addData('key_resp_11.keys',key_resp_11.keys)
        if key_resp_11.keys != None:  # we had a response
            practice_block_2.addData('key_resp_11.rt', key_resp_11.rt)
            practice_block_2.addData('key_resp_11.duration', key_resp_11.duration)
        # the Routine "practice_block_instruction" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "trial_block_p2" ---
        # create an object to store info about Routine trial_block_p2
        trial_block_p2 = data.Routine(
            name='trial_block_p2',
            components=[target_word_text_2, taboo_1_text_2, taboo_2_text_2, taboo_3_text_2, taboo_4_text_2, taboo_5_text_2, key_resp_9],
        )
        trial_block_p2.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        target_word_text_2.setText(target_word)
        taboo_1_text_2.setText(taboo_1)
        taboo_2_text_2.setText(taboo_2)
        taboo_3_text_2.setText(taboo_3)
        taboo_4_text_2.setText(taboo_4)
        taboo_5_text_2.setText(taboo_5)
        # create starting attributes for key_resp_9
        key_resp_9.keys = []
        key_resp_9.rt = []
        _key_resp_9_allKeys = []
        # Run 'Begin Routine' code from code_5
        total_trial_number = total_trial_number + 1
        recorder.set_routine_info(total_trial_number)
        mic.set_routine_info(total_trial_number)
        #mic_p2.set_routine_info(total_trial_number)
        recorder.start_recording("p2")
        recorder.clear_record_time()
        mic.start_recording_async()
        #mic_p2.start_recording_async()
        display.update_words(target_word_text_2.text, taboo_1_text_2.text, taboo_2_text_2.text, taboo_3_text_2.text, taboo_4_text_2.text, taboo_5_text_2.text)
        
        # store start times for trial_block_p2
        trial_block_p2.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        trial_block_p2.tStart = globalClock.getTime(format='float')
        trial_block_p2.status = STARTED
        thisExp.addData('trial_block_p2.started', trial_block_p2.tStart)
        trial_block_p2.maxDuration = 70
        # keep track of which components have finished
        trial_block_p2Components = trial_block_p2.components
        for thisComponent in trial_block_p2.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "trial_block_p2" ---
        # if trial has changed, end Routine now
        if isinstance(practice_block_2, data.TrialHandler2) and thisPractice_block_2.thisN != practice_block_2.thisTrial.thisN:
            continueRoutine = False
        trial_block_p2.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            # is it time to end the Routine? (based on local clock)
            if tThisFlip > trial_block_p2.maxDuration-frameTolerance:
                trial_block_p2.maxDurationReached = True
                continueRoutine = False
            
            # *target_word_text_2* updates
            
            # if target_word_text_2 is starting this frame...
            if target_word_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                target_word_text_2.frameNStart = frameN  # exact frame index
                target_word_text_2.tStart = t  # local t and not account for scr refresh
                target_word_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(target_word_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'target_word_text_2.started')
                # update status
                target_word_text_2.status = STARTED
                target_word_text_2.setAutoDraw(True)
            
            # if target_word_text_2 is active this frame...
            if target_word_text_2.status == STARTED:
                # update params
                pass
            
            # if target_word_text_2 is stopping this frame...
            if target_word_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > target_word_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    target_word_text_2.tStop = t  # not accounting for scr refresh
                    target_word_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    target_word_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'target_word_text_2.stopped')
                    # update status
                    target_word_text_2.status = FINISHED
                    target_word_text_2.setAutoDraw(False)
            
            # *taboo_1_text_2* updates
            
            # if taboo_1_text_2 is starting this frame...
            if taboo_1_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_1_text_2.frameNStart = frameN  # exact frame index
                taboo_1_text_2.tStart = t  # local t and not account for scr refresh
                taboo_1_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_1_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_1_text_2.started')
                # update status
                taboo_1_text_2.status = STARTED
                taboo_1_text_2.setAutoDraw(True)
            
            # if taboo_1_text_2 is active this frame...
            if taboo_1_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_1_text_2 is stopping this frame...
            if taboo_1_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_1_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_1_text_2.tStop = t  # not accounting for scr refresh
                    taboo_1_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_1_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_1_text_2.stopped')
                    # update status
                    taboo_1_text_2.status = FINISHED
                    taboo_1_text_2.setAutoDraw(False)
            
            # *taboo_2_text_2* updates
            
            # if taboo_2_text_2 is starting this frame...
            if taboo_2_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_2_text_2.frameNStart = frameN  # exact frame index
                taboo_2_text_2.tStart = t  # local t and not account for scr refresh
                taboo_2_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_2_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_2_text_2.started')
                # update status
                taboo_2_text_2.status = STARTED
                taboo_2_text_2.setAutoDraw(True)
            
            # if taboo_2_text_2 is active this frame...
            if taboo_2_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_2_text_2 is stopping this frame...
            if taboo_2_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_2_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_2_text_2.tStop = t  # not accounting for scr refresh
                    taboo_2_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_2_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_2_text_2.stopped')
                    # update status
                    taboo_2_text_2.status = FINISHED
                    taboo_2_text_2.setAutoDraw(False)
            
            # *taboo_3_text_2* updates
            
            # if taboo_3_text_2 is starting this frame...
            if taboo_3_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_3_text_2.frameNStart = frameN  # exact frame index
                taboo_3_text_2.tStart = t  # local t and not account for scr refresh
                taboo_3_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_3_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_3_text_2.started')
                # update status
                taboo_3_text_2.status = STARTED
                taboo_3_text_2.setAutoDraw(True)
            
            # if taboo_3_text_2 is active this frame...
            if taboo_3_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_3_text_2 is stopping this frame...
            if taboo_3_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_3_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_3_text_2.tStop = t  # not accounting for scr refresh
                    taboo_3_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_3_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_3_text_2.stopped')
                    # update status
                    taboo_3_text_2.status = FINISHED
                    taboo_3_text_2.setAutoDraw(False)
            
            # *taboo_4_text_2* updates
            
            # if taboo_4_text_2 is starting this frame...
            if taboo_4_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_4_text_2.frameNStart = frameN  # exact frame index
                taboo_4_text_2.tStart = t  # local t and not account for scr refresh
                taboo_4_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_4_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_4_text_2.started')
                # update status
                taboo_4_text_2.status = STARTED
                taboo_4_text_2.setAutoDraw(True)
            
            # if taboo_4_text_2 is active this frame...
            if taboo_4_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_4_text_2 is stopping this frame...
            if taboo_4_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_4_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_4_text_2.tStop = t  # not accounting for scr refresh
                    taboo_4_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_4_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_4_text_2.stopped')
                    # update status
                    taboo_4_text_2.status = FINISHED
                    taboo_4_text_2.setAutoDraw(False)
            
            # *taboo_5_text_2* updates
            
            # if taboo_5_text_2 is starting this frame...
            if taboo_5_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_5_text_2.frameNStart = frameN  # exact frame index
                taboo_5_text_2.tStart = t  # local t and not account for scr refresh
                taboo_5_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_5_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_5_text_2.started')
                # update status
                taboo_5_text_2.status = STARTED
                taboo_5_text_2.setAutoDraw(True)
            
            # if taboo_5_text_2 is active this frame...
            if taboo_5_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_5_text_2 is stopping this frame...
            if taboo_5_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_5_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_5_text_2.tStop = t  # not accounting for scr refresh
                    taboo_5_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_5_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_5_text_2.stopped')
                    # update status
                    taboo_5_text_2.status = FINISHED
                    taboo_5_text_2.setAutoDraw(False)
            
            # *key_resp_9* updates
            waitOnFlip = False
            
            # if key_resp_9 is starting this frame...
            if key_resp_9.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_9.frameNStart = frameN  # exact frame index
                key_resp_9.tStart = t  # local t and not account for scr refresh
                key_resp_9.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_9, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_9.started')
                # update status
                key_resp_9.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_9.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_9.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_9.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_9.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_9_allKeys.extend(theseKeys)
                if len(_key_resp_9_allKeys):
                    key_resp_9.keys = _key_resp_9_allKeys[-1].name  # just the last key pressed
                    key_resp_9.rt = _key_resp_9_allKeys[-1].rt
                    key_resp_9.duration = _key_resp_9_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                trial_block_p2.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in trial_block_p2.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "trial_block_p2" ---
        for thisComponent in trial_block_p2.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for trial_block_p2
        trial_block_p2.tStop = globalClock.getTime(format='float')
        trial_block_p2.tStopRefresh = tThisFlipGlobal
        thisExp.addData('trial_block_p2.stopped', trial_block_p2.tStop)
        # check responses
        if key_resp_9.keys in ['', [], None]:  # No response was made
            key_resp_9.keys = None
        practice_block_2.addData('key_resp_9.keys',key_resp_9.keys)
        if key_resp_9.keys != None:  # we had a response
            practice_block_2.addData('key_resp_9.rt', key_resp_9.rt)
            practice_block_2.addData('key_resp_9.duration', key_resp_9.duration)
        # Run 'End Routine' code from code_5
        recorder.stop_recording()
        record_time_total = recorder.get_record_time()
        mic.stop_recording_async()
        #mic_p2.stop_recording_async()
        
        # the Routine "trial_block_p2" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "preparation" ---
        # create an object to store info about Routine preparation
        preparation = data.Routine(
            name='preparation',
            components=[Preparation_text, key_resp_6],
        )
        preparation.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # create starting attributes for key_resp_6
        key_resp_6.keys = []
        key_resp_6.rt = []
        _key_resp_6_allKeys = []
        # Run 'Begin Routine' code from code_6
        display.set_paragraph(Preparation_text.text)
        # store start times for preparation
        preparation.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        preparation.tStart = globalClock.getTime(format='float')
        preparation.status = STARTED
        thisExp.addData('preparation.started', preparation.tStart)
        preparation.maxDuration = None
        # keep track of which components have finished
        preparationComponents = preparation.components
        for thisComponent in preparation.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "preparation" ---
        # if trial has changed, end Routine now
        if isinstance(practice_block_2, data.TrialHandler2) and thisPractice_block_2.thisN != practice_block_2.thisTrial.thisN:
            continueRoutine = False
        preparation.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *Preparation_text* updates
            
            # if Preparation_text is starting this frame...
            if Preparation_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                Preparation_text.frameNStart = frameN  # exact frame index
                Preparation_text.tStart = t  # local t and not account for scr refresh
                Preparation_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Preparation_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'Preparation_text.started')
                # update status
                Preparation_text.status = STARTED
                Preparation_text.setAutoDraw(True)
            
            # if Preparation_text is active this frame...
            if Preparation_text.status == STARTED:
                # update params
                pass
            
            # *key_resp_6* updates
            waitOnFlip = False
            
            # if key_resp_6 is starting this frame...
            if key_resp_6.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_6.frameNStart = frameN  # exact frame index
                key_resp_6.tStart = t  # local t and not account for scr refresh
                key_resp_6.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_6, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_6.started')
                # update status
                key_resp_6.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_6.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_6.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_6.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_6.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_6_allKeys.extend(theseKeys)
                if len(_key_resp_6_allKeys):
                    key_resp_6.keys = _key_resp_6_allKeys[-1].name  # just the last key pressed
                    key_resp_6.rt = _key_resp_6_allKeys[-1].rt
                    key_resp_6.duration = _key_resp_6_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                preparation.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in preparation.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "preparation" ---
        for thisComponent in preparation.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for preparation
        preparation.tStop = globalClock.getTime(format='float')
        preparation.tStopRefresh = tThisFlipGlobal
        thisExp.addData('preparation.stopped', preparation.tStop)
        # check responses
        if key_resp_6.keys in ['', [], None]:  # No response was made
            key_resp_6.keys = None
        practice_block_2.addData('key_resp_6.keys',key_resp_6.keys)
        if key_resp_6.keys != None:  # we had a response
            practice_block_2.addData('key_resp_6.rt', key_resp_6.rt)
            practice_block_2.addData('key_resp_6.duration', key_resp_6.duration)
        # the Routine "preparation" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
    # completed 1.0 repeats of 'practice_block_2'
    
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    # get names of stimulus parameters
    if practice_block_2.trialList in ([], [None], None):
        params = []
    else:
        params = practice_block_2.trialList[0].keys()
    # save data for this loop
    practice_block_2.saveAsExcel(filename + '.xlsx', sheetName='practice_block_2',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])
    
    # --- Prepare to start Routine "swap_role" ---
    # create an object to store info about Routine swap_role
    swap_role = data.Routine(
        name='swap_role',
        components=[swap_role_text, key_resp_4],
    )
    swap_role.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_4
    key_resp_4.keys = []
    key_resp_4.rt = []
    _key_resp_4_allKeys = []
    # Run 'Begin Routine' code from code_7
    total_trial_number = total_trial_number + 1
    display.set_paragraph(swap_role_text.text)
    # store start times for swap_role
    swap_role.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    swap_role.tStart = globalClock.getTime(format='float')
    swap_role.status = STARTED
    thisExp.addData('swap_role.started', swap_role.tStart)
    swap_role.maxDuration = None
    # keep track of which components have finished
    swap_roleComponents = swap_role.components
    for thisComponent in swap_role.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "swap_role" ---
    swap_role.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *swap_role_text* updates
        
        # if swap_role_text is starting this frame...
        if swap_role_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            swap_role_text.frameNStart = frameN  # exact frame index
            swap_role_text.tStart = t  # local t and not account for scr refresh
            swap_role_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(swap_role_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'swap_role_text.started')
            # update status
            swap_role_text.status = STARTED
            swap_role_text.setAutoDraw(True)
        
        # if swap_role_text is active this frame...
        if swap_role_text.status == STARTED:
            # update params
            pass
        
        # *key_resp_4* updates
        waitOnFlip = False
        
        # if key_resp_4 is starting this frame...
        if key_resp_4.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_4.frameNStart = frameN  # exact frame index
            key_resp_4.tStart = t  # local t and not account for scr refresh
            key_resp_4.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_4, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_4.started')
            # update status
            key_resp_4.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_4.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_4.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_4.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_4.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_4_allKeys.extend(theseKeys)
            if len(_key_resp_4_allKeys):
                key_resp_4.keys = _key_resp_4_allKeys[-1].name  # just the last key pressed
                key_resp_4.rt = _key_resp_4_allKeys[-1].rt
                key_resp_4.duration = _key_resp_4_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            swap_role.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in swap_role.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "swap_role" ---
    for thisComponent in swap_role.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for swap_role
    swap_role.tStop = globalClock.getTime(format='float')
    swap_role.tStopRefresh = tThisFlipGlobal
    thisExp.addData('swap_role.stopped', swap_role.tStop)
    # check responses
    if key_resp_4.keys in ['', [], None]:  # No response was made
        key_resp_4.keys = None
    thisExp.addData('key_resp_4.keys',key_resp_4.keys)
    if key_resp_4.keys != None:  # we had a response
        thisExp.addData('key_resp_4.rt', key_resp_4.rt)
        thisExp.addData('key_resp_4.duration', key_resp_4.duration)
    thisExp.nextEntry()
    # the Routine "swap_role" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "Introduction_before_main" ---
    # create an object to store info about Routine Introduction_before_main
    Introduction_before_main = data.Routine(
        name='Introduction_before_main',
        components=[introduction_before_main, key_resp_3],
    )
    Introduction_before_main.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_3
    key_resp_3.keys = []
    key_resp_3.rt = []
    _key_resp_3_allKeys = []
    # Run 'Begin Routine' code from code_12
    total_trial_number = total_trial_number + 1
    display.set_paragraph(introduction_before_main.text)
    # store start times for Introduction_before_main
    Introduction_before_main.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Introduction_before_main.tStart = globalClock.getTime(format='float')
    Introduction_before_main.status = STARTED
    thisExp.addData('Introduction_before_main.started', Introduction_before_main.tStart)
    Introduction_before_main.maxDuration = None
    # keep track of which components have finished
    Introduction_before_mainComponents = Introduction_before_main.components
    for thisComponent in Introduction_before_main.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "Introduction_before_main" ---
    Introduction_before_main.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *introduction_before_main* updates
        
        # if introduction_before_main is starting this frame...
        if introduction_before_main.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            introduction_before_main.frameNStart = frameN  # exact frame index
            introduction_before_main.tStart = t  # local t and not account for scr refresh
            introduction_before_main.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(introduction_before_main, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'introduction_before_main.started')
            # update status
            introduction_before_main.status = STARTED
            introduction_before_main.setAutoDraw(True)
        
        # if introduction_before_main is active this frame...
        if introduction_before_main.status == STARTED:
            # update params
            pass
        
        # *key_resp_3* updates
        waitOnFlip = False
        
        # if key_resp_3 is starting this frame...
        if key_resp_3.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_3.frameNStart = frameN  # exact frame index
            key_resp_3.tStart = t  # local t and not account for scr refresh
            key_resp_3.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_3, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_3.started')
            # update status
            key_resp_3.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_3.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_3.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_3.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_3.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_3_allKeys.extend(theseKeys)
            if len(_key_resp_3_allKeys):
                key_resp_3.keys = _key_resp_3_allKeys[-1].name  # just the last key pressed
                key_resp_3.rt = _key_resp_3_allKeys[-1].rt
                key_resp_3.duration = _key_resp_3_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            Introduction_before_main.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Introduction_before_main.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "Introduction_before_main" ---
    for thisComponent in Introduction_before_main.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Introduction_before_main
    Introduction_before_main.tStop = globalClock.getTime(format='float')
    Introduction_before_main.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Introduction_before_main.stopped', Introduction_before_main.tStop)
    # check responses
    if key_resp_3.keys in ['', [], None]:  # No response was made
        key_resp_3.keys = None
    thisExp.addData('key_resp_3.keys',key_resp_3.keys)
    if key_resp_3.keys != None:  # we had a response
        thisExp.addData('key_resp_3.rt', key_resp_3.rt)
        thisExp.addData('key_resp_3.duration', key_resp_3.duration)
    thisExp.nextEntry()
    # the Routine "Introduction_before_main" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "Condition_Instruction" ---
    # create an object to store info about Routine Condition_Instruction
    Condition_Instruction = data.Routine(
        name='Condition_Instruction',
        components=[text_3, key_resp_12],
    )
    Condition_Instruction.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_12
    key_resp_12.keys = []
    key_resp_12.rt = []
    _key_resp_12_allKeys = []
    # Run 'Begin Routine' code from code_11
    print(total_trial_number)
    if (total_trial_number == 11):
        text_3.text = f"Please complete this round while {p1_board_condition[0]}."
    elif (total_trial_number == 22):
        text_3.text = f"Please complete this round while {p2_board_condition[0]}."
    elif (total_trial_number == 33):
        text_3.text = f"Please complete this round while {p1_board_condition[1]}."
    elif (total_trial_number == 44):
        text_3.text = f"Please complete this round while {p2_board_condition[1]}."
    
    display.set_paragraph(text_3.text)
    # store start times for Condition_Instruction
    Condition_Instruction.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Condition_Instruction.tStart = globalClock.getTime(format='float')
    Condition_Instruction.status = STARTED
    thisExp.addData('Condition_Instruction.started', Condition_Instruction.tStart)
    Condition_Instruction.maxDuration = None
    # keep track of which components have finished
    Condition_InstructionComponents = Condition_Instruction.components
    for thisComponent in Condition_Instruction.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "Condition_Instruction" ---
    Condition_Instruction.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *text_3* updates
        
        # if text_3 is starting this frame...
        if text_3.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text_3.frameNStart = frameN  # exact frame index
            text_3.tStart = t  # local t and not account for scr refresh
            text_3.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text_3, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text_3.started')
            # update status
            text_3.status = STARTED
            text_3.setAutoDraw(True)
        
        # if text_3 is active this frame...
        if text_3.status == STARTED:
            # update params
            pass
        
        # *key_resp_12* updates
        waitOnFlip = False
        
        # if key_resp_12 is starting this frame...
        if key_resp_12.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_12.frameNStart = frameN  # exact frame index
            key_resp_12.tStart = t  # local t and not account for scr refresh
            key_resp_12.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_12, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_12.started')
            # update status
            key_resp_12.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_12.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_12.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_12.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_12.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_12_allKeys.extend(theseKeys)
            if len(_key_resp_12_allKeys):
                key_resp_12.keys = _key_resp_12_allKeys[-1].name  # just the last key pressed
                key_resp_12.rt = _key_resp_12_allKeys[-1].rt
                key_resp_12.duration = _key_resp_12_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            Condition_Instruction.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Condition_Instruction.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "Condition_Instruction" ---
    for thisComponent in Condition_Instruction.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Condition_Instruction
    Condition_Instruction.tStop = globalClock.getTime(format='float')
    Condition_Instruction.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Condition_Instruction.stopped', Condition_Instruction.tStop)
    # check responses
    if key_resp_12.keys in ['', [], None]:  # No response was made
        key_resp_12.keys = None
    thisExp.addData('key_resp_12.keys',key_resp_12.keys)
    if key_resp_12.keys != None:  # we had a response
        thisExp.addData('key_resp_12.rt', key_resp_12.rt)
        thisExp.addData('key_resp_12.duration', key_resp_12.duration)
    thisExp.nextEntry()
    # the Routine "Condition_Instruction" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    p1_b1 = data.TrialHandler2(
        name='p1_b1',
        nReps=1.0, 
        method='sequential', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions(
        u'data_%s/%s_%s/%s_%s_%s' % (expInfo['condition'],expInfo['participant_1'],expInfo['participant_2'],expInfo['participant_1'],expInfo['participant_2'],"stimuli.xlsx"), 
        selection='0:10'
    )
    , 
        seed=None, 
    )
    thisExp.addLoop(p1_b1)  # add the loop to the experiment
    thisP1_b1 = p1_b1.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisP1_b1.rgb)
    if thisP1_b1 != None:
        for paramName in thisP1_b1:
            globals()[paramName] = thisP1_b1[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    for thisP1_b1 in p1_b1:
        currentLoop = p1_b1
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisP1_b1.rgb)
        if thisP1_b1 != None:
            for paramName in thisP1_b1:
                globals()[paramName] = thisP1_b1[paramName]
        
        # --- Prepare to start Routine "trial_block" ---
        # create an object to store info about Routine trial_block
        trial_block = data.Routine(
            name='trial_block',
            components=[target_word_text, taboo_1_text, taboo_2_text, taboo_3_text, taboo_4_text, taboo_5_text, key_resp_2],
        )
        trial_block.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        target_word_text.setText(target_word)
        taboo_1_text.setText(taboo_1)
        taboo_2_text.setText(taboo_2)
        taboo_3_text.setText(taboo_3)
        taboo_4_text.setText(taboo_4)
        taboo_5_text.setText(taboo_5)
        # create starting attributes for key_resp_2
        key_resp_2.keys = []
        key_resp_2.rt = []
        _key_resp_2_allKeys = []
        # Run 'Begin Routine' code from code_2
        total_trial_number = total_trial_number + 1
        recorder.set_routine_info(total_trial_number)
        mic.set_routine_info(total_trial_number)
        #mic_p2.set_routine_info(total_trial_number)
        recorder.start_recording("p1")
        recorder.clear_record_time()
        mic.start_recording_async()
        #mic_p2.start_recording_async()
        display.update_words(target_word_text.text, taboo_1_text.text, taboo_2_text.text, taboo_3_text.text, taboo_4_text.text, taboo_5_text.text)
        # store start times for trial_block
        trial_block.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        trial_block.tStart = globalClock.getTime(format='float')
        trial_block.status = STARTED
        thisExp.addData('trial_block.started', trial_block.tStart)
        trial_block.maxDuration = 70
        # keep track of which components have finished
        trial_blockComponents = trial_block.components
        for thisComponent in trial_block.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "trial_block" ---
        # if trial has changed, end Routine now
        if isinstance(p1_b1, data.TrialHandler2) and thisP1_b1.thisN != p1_b1.thisTrial.thisN:
            continueRoutine = False
        trial_block.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            # is it time to end the Routine? (based on local clock)
            if tThisFlip > trial_block.maxDuration-frameTolerance:
                trial_block.maxDurationReached = True
                continueRoutine = False
            
            # *target_word_text* updates
            
            # if target_word_text is starting this frame...
            if target_word_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                target_word_text.frameNStart = frameN  # exact frame index
                target_word_text.tStart = t  # local t and not account for scr refresh
                target_word_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(target_word_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'target_word_text.started')
                # update status
                target_word_text.status = STARTED
                target_word_text.setAutoDraw(True)
            
            # if target_word_text is active this frame...
            if target_word_text.status == STARTED:
                # update params
                pass
            
            # if target_word_text is stopping this frame...
            if target_word_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > target_word_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    target_word_text.tStop = t  # not accounting for scr refresh
                    target_word_text.tStopRefresh = tThisFlipGlobal  # on global time
                    target_word_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'target_word_text.stopped')
                    # update status
                    target_word_text.status = FINISHED
                    target_word_text.setAutoDraw(False)
            
            # *taboo_1_text* updates
            
            # if taboo_1_text is starting this frame...
            if taboo_1_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_1_text.frameNStart = frameN  # exact frame index
                taboo_1_text.tStart = t  # local t and not account for scr refresh
                taboo_1_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_1_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_1_text.started')
                # update status
                taboo_1_text.status = STARTED
                taboo_1_text.setAutoDraw(True)
            
            # if taboo_1_text is active this frame...
            if taboo_1_text.status == STARTED:
                # update params
                pass
            
            # if taboo_1_text is stopping this frame...
            if taboo_1_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_1_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_1_text.tStop = t  # not accounting for scr refresh
                    taboo_1_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_1_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_1_text.stopped')
                    # update status
                    taboo_1_text.status = FINISHED
                    taboo_1_text.setAutoDraw(False)
            
            # *taboo_2_text* updates
            
            # if taboo_2_text is starting this frame...
            if taboo_2_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_2_text.frameNStart = frameN  # exact frame index
                taboo_2_text.tStart = t  # local t and not account for scr refresh
                taboo_2_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_2_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_2_text.started')
                # update status
                taboo_2_text.status = STARTED
                taboo_2_text.setAutoDraw(True)
            
            # if taboo_2_text is active this frame...
            if taboo_2_text.status == STARTED:
                # update params
                pass
            
            # if taboo_2_text is stopping this frame...
            if taboo_2_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_2_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_2_text.tStop = t  # not accounting for scr refresh
                    taboo_2_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_2_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_2_text.stopped')
                    # update status
                    taboo_2_text.status = FINISHED
                    taboo_2_text.setAutoDraw(False)
            
            # *taboo_3_text* updates
            
            # if taboo_3_text is starting this frame...
            if taboo_3_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_3_text.frameNStart = frameN  # exact frame index
                taboo_3_text.tStart = t  # local t and not account for scr refresh
                taboo_3_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_3_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_3_text.started')
                # update status
                taboo_3_text.status = STARTED
                taboo_3_text.setAutoDraw(True)
            
            # if taboo_3_text is active this frame...
            if taboo_3_text.status == STARTED:
                # update params
                pass
            
            # if taboo_3_text is stopping this frame...
            if taboo_3_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_3_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_3_text.tStop = t  # not accounting for scr refresh
                    taboo_3_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_3_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_3_text.stopped')
                    # update status
                    taboo_3_text.status = FINISHED
                    taboo_3_text.setAutoDraw(False)
            
            # *taboo_4_text* updates
            
            # if taboo_4_text is starting this frame...
            if taboo_4_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_4_text.frameNStart = frameN  # exact frame index
                taboo_4_text.tStart = t  # local t and not account for scr refresh
                taboo_4_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_4_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_4_text.started')
                # update status
                taboo_4_text.status = STARTED
                taboo_4_text.setAutoDraw(True)
            
            # if taboo_4_text is active this frame...
            if taboo_4_text.status == STARTED:
                # update params
                pass
            
            # if taboo_4_text is stopping this frame...
            if taboo_4_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_4_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_4_text.tStop = t  # not accounting for scr refresh
                    taboo_4_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_4_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_4_text.stopped')
                    # update status
                    taboo_4_text.status = FINISHED
                    taboo_4_text.setAutoDraw(False)
            
            # *taboo_5_text* updates
            
            # if taboo_5_text is starting this frame...
            if taboo_5_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_5_text.frameNStart = frameN  # exact frame index
                taboo_5_text.tStart = t  # local t and not account for scr refresh
                taboo_5_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_5_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_5_text.started')
                # update status
                taboo_5_text.status = STARTED
                taboo_5_text.setAutoDraw(True)
            
            # if taboo_5_text is active this frame...
            if taboo_5_text.status == STARTED:
                # update params
                pass
            
            # if taboo_5_text is stopping this frame...
            if taboo_5_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_5_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_5_text.tStop = t  # not accounting for scr refresh
                    taboo_5_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_5_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_5_text.stopped')
                    # update status
                    taboo_5_text.status = FINISHED
                    taboo_5_text.setAutoDraw(False)
            
            # *key_resp_2* updates
            waitOnFlip = False
            
            # if key_resp_2 is starting this frame...
            if key_resp_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_2.frameNStart = frameN  # exact frame index
                key_resp_2.tStart = t  # local t and not account for scr refresh
                key_resp_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_2.started')
                # update status
                key_resp_2.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_2.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_2.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_2.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_2.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_2_allKeys.extend(theseKeys)
                if len(_key_resp_2_allKeys):
                    key_resp_2.keys = _key_resp_2_allKeys[-1].name  # just the last key pressed
                    key_resp_2.rt = _key_resp_2_allKeys[-1].rt
                    key_resp_2.duration = _key_resp_2_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                trial_block.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in trial_block.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "trial_block" ---
        for thisComponent in trial_block.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for trial_block
        trial_block.tStop = globalClock.getTime(format='float')
        trial_block.tStopRefresh = tThisFlipGlobal
        thisExp.addData('trial_block.stopped', trial_block.tStop)
        # check responses
        if key_resp_2.keys in ['', [], None]:  # No response was made
            key_resp_2.keys = None
        p1_b1.addData('key_resp_2.keys',key_resp_2.keys)
        if key_resp_2.keys != None:  # we had a response
            p1_b1.addData('key_resp_2.rt', key_resp_2.rt)
            p1_b1.addData('key_resp_2.duration', key_resp_2.duration)
        # Run 'End Routine' code from code_2
        recorder.stop_recording()
        record_time_total = recorder.get_record_time()
        mic.stop_recording_async()
        #mic_p2.stop_recording_async()
        #time.sleep(3)
        
        
        # the Routine "trial_block" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "preparation" ---
        # create an object to store info about Routine preparation
        preparation = data.Routine(
            name='preparation',
            components=[Preparation_text, key_resp_6],
        )
        preparation.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # create starting attributes for key_resp_6
        key_resp_6.keys = []
        key_resp_6.rt = []
        _key_resp_6_allKeys = []
        # Run 'Begin Routine' code from code_6
        display.set_paragraph(Preparation_text.text)
        # store start times for preparation
        preparation.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        preparation.tStart = globalClock.getTime(format='float')
        preparation.status = STARTED
        thisExp.addData('preparation.started', preparation.tStart)
        preparation.maxDuration = None
        # keep track of which components have finished
        preparationComponents = preparation.components
        for thisComponent in preparation.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "preparation" ---
        # if trial has changed, end Routine now
        if isinstance(p1_b1, data.TrialHandler2) and thisP1_b1.thisN != p1_b1.thisTrial.thisN:
            continueRoutine = False
        preparation.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *Preparation_text* updates
            
            # if Preparation_text is starting this frame...
            if Preparation_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                Preparation_text.frameNStart = frameN  # exact frame index
                Preparation_text.tStart = t  # local t and not account for scr refresh
                Preparation_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Preparation_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'Preparation_text.started')
                # update status
                Preparation_text.status = STARTED
                Preparation_text.setAutoDraw(True)
            
            # if Preparation_text is active this frame...
            if Preparation_text.status == STARTED:
                # update params
                pass
            
            # *key_resp_6* updates
            waitOnFlip = False
            
            # if key_resp_6 is starting this frame...
            if key_resp_6.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_6.frameNStart = frameN  # exact frame index
                key_resp_6.tStart = t  # local t and not account for scr refresh
                key_resp_6.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_6, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_6.started')
                # update status
                key_resp_6.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_6.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_6.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_6.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_6.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_6_allKeys.extend(theseKeys)
                if len(_key_resp_6_allKeys):
                    key_resp_6.keys = _key_resp_6_allKeys[-1].name  # just the last key pressed
                    key_resp_6.rt = _key_resp_6_allKeys[-1].rt
                    key_resp_6.duration = _key_resp_6_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                preparation.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in preparation.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "preparation" ---
        for thisComponent in preparation.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for preparation
        preparation.tStop = globalClock.getTime(format='float')
        preparation.tStopRefresh = tThisFlipGlobal
        thisExp.addData('preparation.stopped', preparation.tStop)
        # check responses
        if key_resp_6.keys in ['', [], None]:  # No response was made
            key_resp_6.keys = None
        p1_b1.addData('key_resp_6.keys',key_resp_6.keys)
        if key_resp_6.keys != None:  # we had a response
            p1_b1.addData('key_resp_6.rt', key_resp_6.rt)
            p1_b1.addData('key_resp_6.duration', key_resp_6.duration)
        # the Routine "preparation" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
    # completed 1.0 repeats of 'p1_b1'
    
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    # get names of stimulus parameters
    if p1_b1.trialList in ([], [None], None):
        params = []
    else:
        params = p1_b1.trialList[0].keys()
    # save data for this loop
    p1_b1.saveAsExcel(filename + '.xlsx', sheetName='p1_b1',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])
    
    # --- Prepare to start Routine "swap_role" ---
    # create an object to store info about Routine swap_role
    swap_role = data.Routine(
        name='swap_role',
        components=[swap_role_text, key_resp_4],
    )
    swap_role.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_4
    key_resp_4.keys = []
    key_resp_4.rt = []
    _key_resp_4_allKeys = []
    # Run 'Begin Routine' code from code_7
    total_trial_number = total_trial_number + 1
    display.set_paragraph(swap_role_text.text)
    # store start times for swap_role
    swap_role.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    swap_role.tStart = globalClock.getTime(format='float')
    swap_role.status = STARTED
    thisExp.addData('swap_role.started', swap_role.tStart)
    swap_role.maxDuration = None
    # keep track of which components have finished
    swap_roleComponents = swap_role.components
    for thisComponent in swap_role.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "swap_role" ---
    swap_role.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *swap_role_text* updates
        
        # if swap_role_text is starting this frame...
        if swap_role_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            swap_role_text.frameNStart = frameN  # exact frame index
            swap_role_text.tStart = t  # local t and not account for scr refresh
            swap_role_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(swap_role_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'swap_role_text.started')
            # update status
            swap_role_text.status = STARTED
            swap_role_text.setAutoDraw(True)
        
        # if swap_role_text is active this frame...
        if swap_role_text.status == STARTED:
            # update params
            pass
        
        # *key_resp_4* updates
        waitOnFlip = False
        
        # if key_resp_4 is starting this frame...
        if key_resp_4.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_4.frameNStart = frameN  # exact frame index
            key_resp_4.tStart = t  # local t and not account for scr refresh
            key_resp_4.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_4, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_4.started')
            # update status
            key_resp_4.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_4.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_4.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_4.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_4.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_4_allKeys.extend(theseKeys)
            if len(_key_resp_4_allKeys):
                key_resp_4.keys = _key_resp_4_allKeys[-1].name  # just the last key pressed
                key_resp_4.rt = _key_resp_4_allKeys[-1].rt
                key_resp_4.duration = _key_resp_4_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            swap_role.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in swap_role.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "swap_role" ---
    for thisComponent in swap_role.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for swap_role
    swap_role.tStop = globalClock.getTime(format='float')
    swap_role.tStopRefresh = tThisFlipGlobal
    thisExp.addData('swap_role.stopped', swap_role.tStop)
    # check responses
    if key_resp_4.keys in ['', [], None]:  # No response was made
        key_resp_4.keys = None
    thisExp.addData('key_resp_4.keys',key_resp_4.keys)
    if key_resp_4.keys != None:  # we had a response
        thisExp.addData('key_resp_4.rt', key_resp_4.rt)
        thisExp.addData('key_resp_4.duration', key_resp_4.duration)
    thisExp.nextEntry()
    # the Routine "swap_role" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "Condition_Instruction" ---
    # create an object to store info about Routine Condition_Instruction
    Condition_Instruction = data.Routine(
        name='Condition_Instruction',
        components=[text_3, key_resp_12],
    )
    Condition_Instruction.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_12
    key_resp_12.keys = []
    key_resp_12.rt = []
    _key_resp_12_allKeys = []
    # Run 'Begin Routine' code from code_11
    print(total_trial_number)
    if (total_trial_number == 11):
        text_3.text = f"Please complete this round while {p1_board_condition[0]}."
    elif (total_trial_number == 22):
        text_3.text = f"Please complete this round while {p2_board_condition[0]}."
    elif (total_trial_number == 33):
        text_3.text = f"Please complete this round while {p1_board_condition[1]}."
    elif (total_trial_number == 44):
        text_3.text = f"Please complete this round while {p2_board_condition[1]}."
    
    display.set_paragraph(text_3.text)
    # store start times for Condition_Instruction
    Condition_Instruction.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Condition_Instruction.tStart = globalClock.getTime(format='float')
    Condition_Instruction.status = STARTED
    thisExp.addData('Condition_Instruction.started', Condition_Instruction.tStart)
    Condition_Instruction.maxDuration = None
    # keep track of which components have finished
    Condition_InstructionComponents = Condition_Instruction.components
    for thisComponent in Condition_Instruction.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "Condition_Instruction" ---
    Condition_Instruction.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *text_3* updates
        
        # if text_3 is starting this frame...
        if text_3.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text_3.frameNStart = frameN  # exact frame index
            text_3.tStart = t  # local t and not account for scr refresh
            text_3.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text_3, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text_3.started')
            # update status
            text_3.status = STARTED
            text_3.setAutoDraw(True)
        
        # if text_3 is active this frame...
        if text_3.status == STARTED:
            # update params
            pass
        
        # *key_resp_12* updates
        waitOnFlip = False
        
        # if key_resp_12 is starting this frame...
        if key_resp_12.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_12.frameNStart = frameN  # exact frame index
            key_resp_12.tStart = t  # local t and not account for scr refresh
            key_resp_12.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_12, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_12.started')
            # update status
            key_resp_12.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_12.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_12.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_12.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_12.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_12_allKeys.extend(theseKeys)
            if len(_key_resp_12_allKeys):
                key_resp_12.keys = _key_resp_12_allKeys[-1].name  # just the last key pressed
                key_resp_12.rt = _key_resp_12_allKeys[-1].rt
                key_resp_12.duration = _key_resp_12_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            Condition_Instruction.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Condition_Instruction.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "Condition_Instruction" ---
    for thisComponent in Condition_Instruction.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Condition_Instruction
    Condition_Instruction.tStop = globalClock.getTime(format='float')
    Condition_Instruction.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Condition_Instruction.stopped', Condition_Instruction.tStop)
    # check responses
    if key_resp_12.keys in ['', [], None]:  # No response was made
        key_resp_12.keys = None
    thisExp.addData('key_resp_12.keys',key_resp_12.keys)
    if key_resp_12.keys != None:  # we had a response
        thisExp.addData('key_resp_12.rt', key_resp_12.rt)
        thisExp.addData('key_resp_12.duration', key_resp_12.duration)
    thisExp.nextEntry()
    # the Routine "Condition_Instruction" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    p2_b1 = data.TrialHandler2(
        name='p2_b1',
        nReps=1.0, 
        method='sequential', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions(
        u'data_%s/%s_%s/%s_%s_%s' % (expInfo['condition'],expInfo['participant_1'],expInfo['participant_2'],expInfo['participant_1'],expInfo['participant_2'],"stimuli.xlsx"), 
        selection='10:20'
    )
    , 
        seed=None, 
    )
    thisExp.addLoop(p2_b1)  # add the loop to the experiment
    thisP2_b1 = p2_b1.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisP2_b1.rgb)
    if thisP2_b1 != None:
        for paramName in thisP2_b1:
            globals()[paramName] = thisP2_b1[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    for thisP2_b1 in p2_b1:
        currentLoop = p2_b1
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisP2_b1.rgb)
        if thisP2_b1 != None:
            for paramName in thisP2_b1:
                globals()[paramName] = thisP2_b1[paramName]
        
        # --- Prepare to start Routine "trial_block_p2" ---
        # create an object to store info about Routine trial_block_p2
        trial_block_p2 = data.Routine(
            name='trial_block_p2',
            components=[target_word_text_2, taboo_1_text_2, taboo_2_text_2, taboo_3_text_2, taboo_4_text_2, taboo_5_text_2, key_resp_9],
        )
        trial_block_p2.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        target_word_text_2.setText(target_word)
        taboo_1_text_2.setText(taboo_1)
        taboo_2_text_2.setText(taboo_2)
        taboo_3_text_2.setText(taboo_3)
        taboo_4_text_2.setText(taboo_4)
        taboo_5_text_2.setText(taboo_5)
        # create starting attributes for key_resp_9
        key_resp_9.keys = []
        key_resp_9.rt = []
        _key_resp_9_allKeys = []
        # Run 'Begin Routine' code from code_5
        total_trial_number = total_trial_number + 1
        recorder.set_routine_info(total_trial_number)
        mic.set_routine_info(total_trial_number)
        #mic_p2.set_routine_info(total_trial_number)
        recorder.start_recording("p2")
        recorder.clear_record_time()
        mic.start_recording_async()
        #mic_p2.start_recording_async()
        display.update_words(target_word_text_2.text, taboo_1_text_2.text, taboo_2_text_2.text, taboo_3_text_2.text, taboo_4_text_2.text, taboo_5_text_2.text)
        
        # store start times for trial_block_p2
        trial_block_p2.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        trial_block_p2.tStart = globalClock.getTime(format='float')
        trial_block_p2.status = STARTED
        thisExp.addData('trial_block_p2.started', trial_block_p2.tStart)
        trial_block_p2.maxDuration = 70
        # keep track of which components have finished
        trial_block_p2Components = trial_block_p2.components
        for thisComponent in trial_block_p2.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "trial_block_p2" ---
        # if trial has changed, end Routine now
        if isinstance(p2_b1, data.TrialHandler2) and thisP2_b1.thisN != p2_b1.thisTrial.thisN:
            continueRoutine = False
        trial_block_p2.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            # is it time to end the Routine? (based on local clock)
            if tThisFlip > trial_block_p2.maxDuration-frameTolerance:
                trial_block_p2.maxDurationReached = True
                continueRoutine = False
            
            # *target_word_text_2* updates
            
            # if target_word_text_2 is starting this frame...
            if target_word_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                target_word_text_2.frameNStart = frameN  # exact frame index
                target_word_text_2.tStart = t  # local t and not account for scr refresh
                target_word_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(target_word_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'target_word_text_2.started')
                # update status
                target_word_text_2.status = STARTED
                target_word_text_2.setAutoDraw(True)
            
            # if target_word_text_2 is active this frame...
            if target_word_text_2.status == STARTED:
                # update params
                pass
            
            # if target_word_text_2 is stopping this frame...
            if target_word_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > target_word_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    target_word_text_2.tStop = t  # not accounting for scr refresh
                    target_word_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    target_word_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'target_word_text_2.stopped')
                    # update status
                    target_word_text_2.status = FINISHED
                    target_word_text_2.setAutoDraw(False)
            
            # *taboo_1_text_2* updates
            
            # if taboo_1_text_2 is starting this frame...
            if taboo_1_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_1_text_2.frameNStart = frameN  # exact frame index
                taboo_1_text_2.tStart = t  # local t and not account for scr refresh
                taboo_1_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_1_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_1_text_2.started')
                # update status
                taboo_1_text_2.status = STARTED
                taboo_1_text_2.setAutoDraw(True)
            
            # if taboo_1_text_2 is active this frame...
            if taboo_1_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_1_text_2 is stopping this frame...
            if taboo_1_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_1_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_1_text_2.tStop = t  # not accounting for scr refresh
                    taboo_1_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_1_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_1_text_2.stopped')
                    # update status
                    taboo_1_text_2.status = FINISHED
                    taboo_1_text_2.setAutoDraw(False)
            
            # *taboo_2_text_2* updates
            
            # if taboo_2_text_2 is starting this frame...
            if taboo_2_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_2_text_2.frameNStart = frameN  # exact frame index
                taboo_2_text_2.tStart = t  # local t and not account for scr refresh
                taboo_2_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_2_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_2_text_2.started')
                # update status
                taboo_2_text_2.status = STARTED
                taboo_2_text_2.setAutoDraw(True)
            
            # if taboo_2_text_2 is active this frame...
            if taboo_2_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_2_text_2 is stopping this frame...
            if taboo_2_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_2_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_2_text_2.tStop = t  # not accounting for scr refresh
                    taboo_2_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_2_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_2_text_2.stopped')
                    # update status
                    taboo_2_text_2.status = FINISHED
                    taboo_2_text_2.setAutoDraw(False)
            
            # *taboo_3_text_2* updates
            
            # if taboo_3_text_2 is starting this frame...
            if taboo_3_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_3_text_2.frameNStart = frameN  # exact frame index
                taboo_3_text_2.tStart = t  # local t and not account for scr refresh
                taboo_3_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_3_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_3_text_2.started')
                # update status
                taboo_3_text_2.status = STARTED
                taboo_3_text_2.setAutoDraw(True)
            
            # if taboo_3_text_2 is active this frame...
            if taboo_3_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_3_text_2 is stopping this frame...
            if taboo_3_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_3_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_3_text_2.tStop = t  # not accounting for scr refresh
                    taboo_3_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_3_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_3_text_2.stopped')
                    # update status
                    taboo_3_text_2.status = FINISHED
                    taboo_3_text_2.setAutoDraw(False)
            
            # *taboo_4_text_2* updates
            
            # if taboo_4_text_2 is starting this frame...
            if taboo_4_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_4_text_2.frameNStart = frameN  # exact frame index
                taboo_4_text_2.tStart = t  # local t and not account for scr refresh
                taboo_4_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_4_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_4_text_2.started')
                # update status
                taboo_4_text_2.status = STARTED
                taboo_4_text_2.setAutoDraw(True)
            
            # if taboo_4_text_2 is active this frame...
            if taboo_4_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_4_text_2 is stopping this frame...
            if taboo_4_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_4_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_4_text_2.tStop = t  # not accounting for scr refresh
                    taboo_4_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_4_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_4_text_2.stopped')
                    # update status
                    taboo_4_text_2.status = FINISHED
                    taboo_4_text_2.setAutoDraw(False)
            
            # *taboo_5_text_2* updates
            
            # if taboo_5_text_2 is starting this frame...
            if taboo_5_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_5_text_2.frameNStart = frameN  # exact frame index
                taboo_5_text_2.tStart = t  # local t and not account for scr refresh
                taboo_5_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_5_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_5_text_2.started')
                # update status
                taboo_5_text_2.status = STARTED
                taboo_5_text_2.setAutoDraw(True)
            
            # if taboo_5_text_2 is active this frame...
            if taboo_5_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_5_text_2 is stopping this frame...
            if taboo_5_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_5_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_5_text_2.tStop = t  # not accounting for scr refresh
                    taboo_5_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_5_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_5_text_2.stopped')
                    # update status
                    taboo_5_text_2.status = FINISHED
                    taboo_5_text_2.setAutoDraw(False)
            
            # *key_resp_9* updates
            waitOnFlip = False
            
            # if key_resp_9 is starting this frame...
            if key_resp_9.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_9.frameNStart = frameN  # exact frame index
                key_resp_9.tStart = t  # local t and not account for scr refresh
                key_resp_9.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_9, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_9.started')
                # update status
                key_resp_9.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_9.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_9.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_9.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_9.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_9_allKeys.extend(theseKeys)
                if len(_key_resp_9_allKeys):
                    key_resp_9.keys = _key_resp_9_allKeys[-1].name  # just the last key pressed
                    key_resp_9.rt = _key_resp_9_allKeys[-1].rt
                    key_resp_9.duration = _key_resp_9_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                trial_block_p2.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in trial_block_p2.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "trial_block_p2" ---
        for thisComponent in trial_block_p2.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for trial_block_p2
        trial_block_p2.tStop = globalClock.getTime(format='float')
        trial_block_p2.tStopRefresh = tThisFlipGlobal
        thisExp.addData('trial_block_p2.stopped', trial_block_p2.tStop)
        # check responses
        if key_resp_9.keys in ['', [], None]:  # No response was made
            key_resp_9.keys = None
        p2_b1.addData('key_resp_9.keys',key_resp_9.keys)
        if key_resp_9.keys != None:  # we had a response
            p2_b1.addData('key_resp_9.rt', key_resp_9.rt)
            p2_b1.addData('key_resp_9.duration', key_resp_9.duration)
        # Run 'End Routine' code from code_5
        recorder.stop_recording()
        record_time_total = recorder.get_record_time()
        mic.stop_recording_async()
        #mic_p2.stop_recording_async()
        
        # the Routine "trial_block_p2" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "preparation" ---
        # create an object to store info about Routine preparation
        preparation = data.Routine(
            name='preparation',
            components=[Preparation_text, key_resp_6],
        )
        preparation.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # create starting attributes for key_resp_6
        key_resp_6.keys = []
        key_resp_6.rt = []
        _key_resp_6_allKeys = []
        # Run 'Begin Routine' code from code_6
        display.set_paragraph(Preparation_text.text)
        # store start times for preparation
        preparation.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        preparation.tStart = globalClock.getTime(format='float')
        preparation.status = STARTED
        thisExp.addData('preparation.started', preparation.tStart)
        preparation.maxDuration = None
        # keep track of which components have finished
        preparationComponents = preparation.components
        for thisComponent in preparation.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "preparation" ---
        # if trial has changed, end Routine now
        if isinstance(p2_b1, data.TrialHandler2) and thisP2_b1.thisN != p2_b1.thisTrial.thisN:
            continueRoutine = False
        preparation.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *Preparation_text* updates
            
            # if Preparation_text is starting this frame...
            if Preparation_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                Preparation_text.frameNStart = frameN  # exact frame index
                Preparation_text.tStart = t  # local t and not account for scr refresh
                Preparation_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Preparation_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'Preparation_text.started')
                # update status
                Preparation_text.status = STARTED
                Preparation_text.setAutoDraw(True)
            
            # if Preparation_text is active this frame...
            if Preparation_text.status == STARTED:
                # update params
                pass
            
            # *key_resp_6* updates
            waitOnFlip = False
            
            # if key_resp_6 is starting this frame...
            if key_resp_6.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_6.frameNStart = frameN  # exact frame index
                key_resp_6.tStart = t  # local t and not account for scr refresh
                key_resp_6.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_6, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_6.started')
                # update status
                key_resp_6.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_6.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_6.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_6.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_6.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_6_allKeys.extend(theseKeys)
                if len(_key_resp_6_allKeys):
                    key_resp_6.keys = _key_resp_6_allKeys[-1].name  # just the last key pressed
                    key_resp_6.rt = _key_resp_6_allKeys[-1].rt
                    key_resp_6.duration = _key_resp_6_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                preparation.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in preparation.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "preparation" ---
        for thisComponent in preparation.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for preparation
        preparation.tStop = globalClock.getTime(format='float')
        preparation.tStopRefresh = tThisFlipGlobal
        thisExp.addData('preparation.stopped', preparation.tStop)
        # check responses
        if key_resp_6.keys in ['', [], None]:  # No response was made
            key_resp_6.keys = None
        p2_b1.addData('key_resp_6.keys',key_resp_6.keys)
        if key_resp_6.keys != None:  # we had a response
            p2_b1.addData('key_resp_6.rt', key_resp_6.rt)
            p2_b1.addData('key_resp_6.duration', key_resp_6.duration)
        # the Routine "preparation" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
    # completed 1.0 repeats of 'p2_b1'
    
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    # get names of stimulus parameters
    if p2_b1.trialList in ([], [None], None):
        params = []
    else:
        params = p2_b1.trialList[0].keys()
    # save data for this loop
    p2_b1.saveAsExcel(filename + '.xlsx', sheetName='p2_b1',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])
    
    # --- Prepare to start Routine "swap_role" ---
    # create an object to store info about Routine swap_role
    swap_role = data.Routine(
        name='swap_role',
        components=[swap_role_text, key_resp_4],
    )
    swap_role.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_4
    key_resp_4.keys = []
    key_resp_4.rt = []
    _key_resp_4_allKeys = []
    # Run 'Begin Routine' code from code_7
    total_trial_number = total_trial_number + 1
    display.set_paragraph(swap_role_text.text)
    # store start times for swap_role
    swap_role.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    swap_role.tStart = globalClock.getTime(format='float')
    swap_role.status = STARTED
    thisExp.addData('swap_role.started', swap_role.tStart)
    swap_role.maxDuration = None
    # keep track of which components have finished
    swap_roleComponents = swap_role.components
    for thisComponent in swap_role.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "swap_role" ---
    swap_role.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *swap_role_text* updates
        
        # if swap_role_text is starting this frame...
        if swap_role_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            swap_role_text.frameNStart = frameN  # exact frame index
            swap_role_text.tStart = t  # local t and not account for scr refresh
            swap_role_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(swap_role_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'swap_role_text.started')
            # update status
            swap_role_text.status = STARTED
            swap_role_text.setAutoDraw(True)
        
        # if swap_role_text is active this frame...
        if swap_role_text.status == STARTED:
            # update params
            pass
        
        # *key_resp_4* updates
        waitOnFlip = False
        
        # if key_resp_4 is starting this frame...
        if key_resp_4.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_4.frameNStart = frameN  # exact frame index
            key_resp_4.tStart = t  # local t and not account for scr refresh
            key_resp_4.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_4, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_4.started')
            # update status
            key_resp_4.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_4.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_4.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_4.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_4.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_4_allKeys.extend(theseKeys)
            if len(_key_resp_4_allKeys):
                key_resp_4.keys = _key_resp_4_allKeys[-1].name  # just the last key pressed
                key_resp_4.rt = _key_resp_4_allKeys[-1].rt
                key_resp_4.duration = _key_resp_4_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            swap_role.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in swap_role.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "swap_role" ---
    for thisComponent in swap_role.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for swap_role
    swap_role.tStop = globalClock.getTime(format='float')
    swap_role.tStopRefresh = tThisFlipGlobal
    thisExp.addData('swap_role.stopped', swap_role.tStop)
    # check responses
    if key_resp_4.keys in ['', [], None]:  # No response was made
        key_resp_4.keys = None
    thisExp.addData('key_resp_4.keys',key_resp_4.keys)
    if key_resp_4.keys != None:  # we had a response
        thisExp.addData('key_resp_4.rt', key_resp_4.rt)
        thisExp.addData('key_resp_4.duration', key_resp_4.duration)
    thisExp.nextEntry()
    # the Routine "swap_role" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "Condition_Instruction" ---
    # create an object to store info about Routine Condition_Instruction
    Condition_Instruction = data.Routine(
        name='Condition_Instruction',
        components=[text_3, key_resp_12],
    )
    Condition_Instruction.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_12
    key_resp_12.keys = []
    key_resp_12.rt = []
    _key_resp_12_allKeys = []
    # Run 'Begin Routine' code from code_11
    print(total_trial_number)
    if (total_trial_number == 11):
        text_3.text = f"Please complete this round while {p1_board_condition[0]}."
    elif (total_trial_number == 22):
        text_3.text = f"Please complete this round while {p2_board_condition[0]}."
    elif (total_trial_number == 33):
        text_3.text = f"Please complete this round while {p1_board_condition[1]}."
    elif (total_trial_number == 44):
        text_3.text = f"Please complete this round while {p2_board_condition[1]}."
    
    display.set_paragraph(text_3.text)
    # store start times for Condition_Instruction
    Condition_Instruction.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Condition_Instruction.tStart = globalClock.getTime(format='float')
    Condition_Instruction.status = STARTED
    thisExp.addData('Condition_Instruction.started', Condition_Instruction.tStart)
    Condition_Instruction.maxDuration = None
    # keep track of which components have finished
    Condition_InstructionComponents = Condition_Instruction.components
    for thisComponent in Condition_Instruction.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "Condition_Instruction" ---
    Condition_Instruction.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *text_3* updates
        
        # if text_3 is starting this frame...
        if text_3.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text_3.frameNStart = frameN  # exact frame index
            text_3.tStart = t  # local t and not account for scr refresh
            text_3.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text_3, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text_3.started')
            # update status
            text_3.status = STARTED
            text_3.setAutoDraw(True)
        
        # if text_3 is active this frame...
        if text_3.status == STARTED:
            # update params
            pass
        
        # *key_resp_12* updates
        waitOnFlip = False
        
        # if key_resp_12 is starting this frame...
        if key_resp_12.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_12.frameNStart = frameN  # exact frame index
            key_resp_12.tStart = t  # local t and not account for scr refresh
            key_resp_12.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_12, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_12.started')
            # update status
            key_resp_12.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_12.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_12.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_12.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_12.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_12_allKeys.extend(theseKeys)
            if len(_key_resp_12_allKeys):
                key_resp_12.keys = _key_resp_12_allKeys[-1].name  # just the last key pressed
                key_resp_12.rt = _key_resp_12_allKeys[-1].rt
                key_resp_12.duration = _key_resp_12_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            Condition_Instruction.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Condition_Instruction.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "Condition_Instruction" ---
    for thisComponent in Condition_Instruction.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Condition_Instruction
    Condition_Instruction.tStop = globalClock.getTime(format='float')
    Condition_Instruction.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Condition_Instruction.stopped', Condition_Instruction.tStop)
    # check responses
    if key_resp_12.keys in ['', [], None]:  # No response was made
        key_resp_12.keys = None
    thisExp.addData('key_resp_12.keys',key_resp_12.keys)
    if key_resp_12.keys != None:  # we had a response
        thisExp.addData('key_resp_12.rt', key_resp_12.rt)
        thisExp.addData('key_resp_12.duration', key_resp_12.duration)
    thisExp.nextEntry()
    # the Routine "Condition_Instruction" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    p1_b2 = data.TrialHandler2(
        name='p1_b2',
        nReps=1.0, 
        method='sequential', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions(
        u'data_%s/%s_%s/%s_%s_%s' % (expInfo['condition'],expInfo['participant_1'],expInfo['participant_2'],expInfo['participant_1'],expInfo['participant_2'],"stimuli.xlsx"), 
        selection='20:30'
    )
    , 
        seed=None, 
    )
    thisExp.addLoop(p1_b2)  # add the loop to the experiment
    thisP1_b2 = p1_b2.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisP1_b2.rgb)
    if thisP1_b2 != None:
        for paramName in thisP1_b2:
            globals()[paramName] = thisP1_b2[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    for thisP1_b2 in p1_b2:
        currentLoop = p1_b2
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisP1_b2.rgb)
        if thisP1_b2 != None:
            for paramName in thisP1_b2:
                globals()[paramName] = thisP1_b2[paramName]
        
        # --- Prepare to start Routine "trial_block" ---
        # create an object to store info about Routine trial_block
        trial_block = data.Routine(
            name='trial_block',
            components=[target_word_text, taboo_1_text, taboo_2_text, taboo_3_text, taboo_4_text, taboo_5_text, key_resp_2],
        )
        trial_block.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        target_word_text.setText(target_word)
        taboo_1_text.setText(taboo_1)
        taboo_2_text.setText(taboo_2)
        taboo_3_text.setText(taboo_3)
        taboo_4_text.setText(taboo_4)
        taboo_5_text.setText(taboo_5)
        # create starting attributes for key_resp_2
        key_resp_2.keys = []
        key_resp_2.rt = []
        _key_resp_2_allKeys = []
        # Run 'Begin Routine' code from code_2
        total_trial_number = total_trial_number + 1
        recorder.set_routine_info(total_trial_number)
        mic.set_routine_info(total_trial_number)
        #mic_p2.set_routine_info(total_trial_number)
        recorder.start_recording("p1")
        recorder.clear_record_time()
        mic.start_recording_async()
        #mic_p2.start_recording_async()
        display.update_words(target_word_text.text, taboo_1_text.text, taboo_2_text.text, taboo_3_text.text, taboo_4_text.text, taboo_5_text.text)
        # store start times for trial_block
        trial_block.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        trial_block.tStart = globalClock.getTime(format='float')
        trial_block.status = STARTED
        thisExp.addData('trial_block.started', trial_block.tStart)
        trial_block.maxDuration = 70
        # keep track of which components have finished
        trial_blockComponents = trial_block.components
        for thisComponent in trial_block.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "trial_block" ---
        # if trial has changed, end Routine now
        if isinstance(p1_b2, data.TrialHandler2) and thisP1_b2.thisN != p1_b2.thisTrial.thisN:
            continueRoutine = False
        trial_block.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            # is it time to end the Routine? (based on local clock)
            if tThisFlip > trial_block.maxDuration-frameTolerance:
                trial_block.maxDurationReached = True
                continueRoutine = False
            
            # *target_word_text* updates
            
            # if target_word_text is starting this frame...
            if target_word_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                target_word_text.frameNStart = frameN  # exact frame index
                target_word_text.tStart = t  # local t and not account for scr refresh
                target_word_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(target_word_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'target_word_text.started')
                # update status
                target_word_text.status = STARTED
                target_word_text.setAutoDraw(True)
            
            # if target_word_text is active this frame...
            if target_word_text.status == STARTED:
                # update params
                pass
            
            # if target_word_text is stopping this frame...
            if target_word_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > target_word_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    target_word_text.tStop = t  # not accounting for scr refresh
                    target_word_text.tStopRefresh = tThisFlipGlobal  # on global time
                    target_word_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'target_word_text.stopped')
                    # update status
                    target_word_text.status = FINISHED
                    target_word_text.setAutoDraw(False)
            
            # *taboo_1_text* updates
            
            # if taboo_1_text is starting this frame...
            if taboo_1_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_1_text.frameNStart = frameN  # exact frame index
                taboo_1_text.tStart = t  # local t and not account for scr refresh
                taboo_1_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_1_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_1_text.started')
                # update status
                taboo_1_text.status = STARTED
                taboo_1_text.setAutoDraw(True)
            
            # if taboo_1_text is active this frame...
            if taboo_1_text.status == STARTED:
                # update params
                pass
            
            # if taboo_1_text is stopping this frame...
            if taboo_1_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_1_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_1_text.tStop = t  # not accounting for scr refresh
                    taboo_1_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_1_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_1_text.stopped')
                    # update status
                    taboo_1_text.status = FINISHED
                    taboo_1_text.setAutoDraw(False)
            
            # *taboo_2_text* updates
            
            # if taboo_2_text is starting this frame...
            if taboo_2_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_2_text.frameNStart = frameN  # exact frame index
                taboo_2_text.tStart = t  # local t and not account for scr refresh
                taboo_2_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_2_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_2_text.started')
                # update status
                taboo_2_text.status = STARTED
                taboo_2_text.setAutoDraw(True)
            
            # if taboo_2_text is active this frame...
            if taboo_2_text.status == STARTED:
                # update params
                pass
            
            # if taboo_2_text is stopping this frame...
            if taboo_2_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_2_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_2_text.tStop = t  # not accounting for scr refresh
                    taboo_2_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_2_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_2_text.stopped')
                    # update status
                    taboo_2_text.status = FINISHED
                    taboo_2_text.setAutoDraw(False)
            
            # *taboo_3_text* updates
            
            # if taboo_3_text is starting this frame...
            if taboo_3_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_3_text.frameNStart = frameN  # exact frame index
                taboo_3_text.tStart = t  # local t and not account for scr refresh
                taboo_3_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_3_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_3_text.started')
                # update status
                taboo_3_text.status = STARTED
                taboo_3_text.setAutoDraw(True)
            
            # if taboo_3_text is active this frame...
            if taboo_3_text.status == STARTED:
                # update params
                pass
            
            # if taboo_3_text is stopping this frame...
            if taboo_3_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_3_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_3_text.tStop = t  # not accounting for scr refresh
                    taboo_3_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_3_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_3_text.stopped')
                    # update status
                    taboo_3_text.status = FINISHED
                    taboo_3_text.setAutoDraw(False)
            
            # *taboo_4_text* updates
            
            # if taboo_4_text is starting this frame...
            if taboo_4_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_4_text.frameNStart = frameN  # exact frame index
                taboo_4_text.tStart = t  # local t and not account for scr refresh
                taboo_4_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_4_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_4_text.started')
                # update status
                taboo_4_text.status = STARTED
                taboo_4_text.setAutoDraw(True)
            
            # if taboo_4_text is active this frame...
            if taboo_4_text.status == STARTED:
                # update params
                pass
            
            # if taboo_4_text is stopping this frame...
            if taboo_4_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_4_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_4_text.tStop = t  # not accounting for scr refresh
                    taboo_4_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_4_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_4_text.stopped')
                    # update status
                    taboo_4_text.status = FINISHED
                    taboo_4_text.setAutoDraw(False)
            
            # *taboo_5_text* updates
            
            # if taboo_5_text is starting this frame...
            if taboo_5_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_5_text.frameNStart = frameN  # exact frame index
                taboo_5_text.tStart = t  # local t and not account for scr refresh
                taboo_5_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_5_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_5_text.started')
                # update status
                taboo_5_text.status = STARTED
                taboo_5_text.setAutoDraw(True)
            
            # if taboo_5_text is active this frame...
            if taboo_5_text.status == STARTED:
                # update params
                pass
            
            # if taboo_5_text is stopping this frame...
            if taboo_5_text.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_5_text.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_5_text.tStop = t  # not accounting for scr refresh
                    taboo_5_text.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_5_text.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_5_text.stopped')
                    # update status
                    taboo_5_text.status = FINISHED
                    taboo_5_text.setAutoDraw(False)
            
            # *key_resp_2* updates
            waitOnFlip = False
            
            # if key_resp_2 is starting this frame...
            if key_resp_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_2.frameNStart = frameN  # exact frame index
                key_resp_2.tStart = t  # local t and not account for scr refresh
                key_resp_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_2.started')
                # update status
                key_resp_2.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_2.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_2.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_2.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_2.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_2_allKeys.extend(theseKeys)
                if len(_key_resp_2_allKeys):
                    key_resp_2.keys = _key_resp_2_allKeys[-1].name  # just the last key pressed
                    key_resp_2.rt = _key_resp_2_allKeys[-1].rt
                    key_resp_2.duration = _key_resp_2_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                trial_block.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in trial_block.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "trial_block" ---
        for thisComponent in trial_block.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for trial_block
        trial_block.tStop = globalClock.getTime(format='float')
        trial_block.tStopRefresh = tThisFlipGlobal
        thisExp.addData('trial_block.stopped', trial_block.tStop)
        # check responses
        if key_resp_2.keys in ['', [], None]:  # No response was made
            key_resp_2.keys = None
        p1_b2.addData('key_resp_2.keys',key_resp_2.keys)
        if key_resp_2.keys != None:  # we had a response
            p1_b2.addData('key_resp_2.rt', key_resp_2.rt)
            p1_b2.addData('key_resp_2.duration', key_resp_2.duration)
        # Run 'End Routine' code from code_2
        recorder.stop_recording()
        record_time_total = recorder.get_record_time()
        mic.stop_recording_async()
        #mic_p2.stop_recording_async()
        #time.sleep(3)
        
        
        # the Routine "trial_block" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "preparation" ---
        # create an object to store info about Routine preparation
        preparation = data.Routine(
            name='preparation',
            components=[Preparation_text, key_resp_6],
        )
        preparation.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # create starting attributes for key_resp_6
        key_resp_6.keys = []
        key_resp_6.rt = []
        _key_resp_6_allKeys = []
        # Run 'Begin Routine' code from code_6
        display.set_paragraph(Preparation_text.text)
        # store start times for preparation
        preparation.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        preparation.tStart = globalClock.getTime(format='float')
        preparation.status = STARTED
        thisExp.addData('preparation.started', preparation.tStart)
        preparation.maxDuration = None
        # keep track of which components have finished
        preparationComponents = preparation.components
        for thisComponent in preparation.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "preparation" ---
        # if trial has changed, end Routine now
        if isinstance(p1_b2, data.TrialHandler2) and thisP1_b2.thisN != p1_b2.thisTrial.thisN:
            continueRoutine = False
        preparation.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *Preparation_text* updates
            
            # if Preparation_text is starting this frame...
            if Preparation_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                Preparation_text.frameNStart = frameN  # exact frame index
                Preparation_text.tStart = t  # local t and not account for scr refresh
                Preparation_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Preparation_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'Preparation_text.started')
                # update status
                Preparation_text.status = STARTED
                Preparation_text.setAutoDraw(True)
            
            # if Preparation_text is active this frame...
            if Preparation_text.status == STARTED:
                # update params
                pass
            
            # *key_resp_6* updates
            waitOnFlip = False
            
            # if key_resp_6 is starting this frame...
            if key_resp_6.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_6.frameNStart = frameN  # exact frame index
                key_resp_6.tStart = t  # local t and not account for scr refresh
                key_resp_6.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_6, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_6.started')
                # update status
                key_resp_6.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_6.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_6.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_6.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_6.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_6_allKeys.extend(theseKeys)
                if len(_key_resp_6_allKeys):
                    key_resp_6.keys = _key_resp_6_allKeys[-1].name  # just the last key pressed
                    key_resp_6.rt = _key_resp_6_allKeys[-1].rt
                    key_resp_6.duration = _key_resp_6_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                preparation.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in preparation.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "preparation" ---
        for thisComponent in preparation.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for preparation
        preparation.tStop = globalClock.getTime(format='float')
        preparation.tStopRefresh = tThisFlipGlobal
        thisExp.addData('preparation.stopped', preparation.tStop)
        # check responses
        if key_resp_6.keys in ['', [], None]:  # No response was made
            key_resp_6.keys = None
        p1_b2.addData('key_resp_6.keys',key_resp_6.keys)
        if key_resp_6.keys != None:  # we had a response
            p1_b2.addData('key_resp_6.rt', key_resp_6.rt)
            p1_b2.addData('key_resp_6.duration', key_resp_6.duration)
        # the Routine "preparation" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
    # completed 1.0 repeats of 'p1_b2'
    
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    # get names of stimulus parameters
    if p1_b2.trialList in ([], [None], None):
        params = []
    else:
        params = p1_b2.trialList[0].keys()
    # save data for this loop
    p1_b2.saveAsExcel(filename + '.xlsx', sheetName='p1_b2',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])
    
    # --- Prepare to start Routine "swap_role" ---
    # create an object to store info about Routine swap_role
    swap_role = data.Routine(
        name='swap_role',
        components=[swap_role_text, key_resp_4],
    )
    swap_role.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_4
    key_resp_4.keys = []
    key_resp_4.rt = []
    _key_resp_4_allKeys = []
    # Run 'Begin Routine' code from code_7
    total_trial_number = total_trial_number + 1
    display.set_paragraph(swap_role_text.text)
    # store start times for swap_role
    swap_role.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    swap_role.tStart = globalClock.getTime(format='float')
    swap_role.status = STARTED
    thisExp.addData('swap_role.started', swap_role.tStart)
    swap_role.maxDuration = None
    # keep track of which components have finished
    swap_roleComponents = swap_role.components
    for thisComponent in swap_role.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "swap_role" ---
    swap_role.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *swap_role_text* updates
        
        # if swap_role_text is starting this frame...
        if swap_role_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            swap_role_text.frameNStart = frameN  # exact frame index
            swap_role_text.tStart = t  # local t and not account for scr refresh
            swap_role_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(swap_role_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'swap_role_text.started')
            # update status
            swap_role_text.status = STARTED
            swap_role_text.setAutoDraw(True)
        
        # if swap_role_text is active this frame...
        if swap_role_text.status == STARTED:
            # update params
            pass
        
        # *key_resp_4* updates
        waitOnFlip = False
        
        # if key_resp_4 is starting this frame...
        if key_resp_4.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_4.frameNStart = frameN  # exact frame index
            key_resp_4.tStart = t  # local t and not account for scr refresh
            key_resp_4.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_4, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_4.started')
            # update status
            key_resp_4.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_4.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_4.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_4.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_4.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_4_allKeys.extend(theseKeys)
            if len(_key_resp_4_allKeys):
                key_resp_4.keys = _key_resp_4_allKeys[-1].name  # just the last key pressed
                key_resp_4.rt = _key_resp_4_allKeys[-1].rt
                key_resp_4.duration = _key_resp_4_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            swap_role.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in swap_role.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "swap_role" ---
    for thisComponent in swap_role.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for swap_role
    swap_role.tStop = globalClock.getTime(format='float')
    swap_role.tStopRefresh = tThisFlipGlobal
    thisExp.addData('swap_role.stopped', swap_role.tStop)
    # check responses
    if key_resp_4.keys in ['', [], None]:  # No response was made
        key_resp_4.keys = None
    thisExp.addData('key_resp_4.keys',key_resp_4.keys)
    if key_resp_4.keys != None:  # we had a response
        thisExp.addData('key_resp_4.rt', key_resp_4.rt)
        thisExp.addData('key_resp_4.duration', key_resp_4.duration)
    thisExp.nextEntry()
    # the Routine "swap_role" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "Condition_Instruction" ---
    # create an object to store info about Routine Condition_Instruction
    Condition_Instruction = data.Routine(
        name='Condition_Instruction',
        components=[text_3, key_resp_12],
    )
    Condition_Instruction.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_12
    key_resp_12.keys = []
    key_resp_12.rt = []
    _key_resp_12_allKeys = []
    # Run 'Begin Routine' code from code_11
    print(total_trial_number)
    if (total_trial_number == 11):
        text_3.text = f"Please complete this round while {p1_board_condition[0]}."
    elif (total_trial_number == 22):
        text_3.text = f"Please complete this round while {p2_board_condition[0]}."
    elif (total_trial_number == 33):
        text_3.text = f"Please complete this round while {p1_board_condition[1]}."
    elif (total_trial_number == 44):
        text_3.text = f"Please complete this round while {p2_board_condition[1]}."
    
    display.set_paragraph(text_3.text)
    # store start times for Condition_Instruction
    Condition_Instruction.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Condition_Instruction.tStart = globalClock.getTime(format='float')
    Condition_Instruction.status = STARTED
    thisExp.addData('Condition_Instruction.started', Condition_Instruction.tStart)
    Condition_Instruction.maxDuration = None
    # keep track of which components have finished
    Condition_InstructionComponents = Condition_Instruction.components
    for thisComponent in Condition_Instruction.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "Condition_Instruction" ---
    Condition_Instruction.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *text_3* updates
        
        # if text_3 is starting this frame...
        if text_3.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text_3.frameNStart = frameN  # exact frame index
            text_3.tStart = t  # local t and not account for scr refresh
            text_3.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text_3, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text_3.started')
            # update status
            text_3.status = STARTED
            text_3.setAutoDraw(True)
        
        # if text_3 is active this frame...
        if text_3.status == STARTED:
            # update params
            pass
        
        # *key_resp_12* updates
        waitOnFlip = False
        
        # if key_resp_12 is starting this frame...
        if key_resp_12.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_12.frameNStart = frameN  # exact frame index
            key_resp_12.tStart = t  # local t and not account for scr refresh
            key_resp_12.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_12, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_12.started')
            # update status
            key_resp_12.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_12.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_12.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_12.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_12.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_12_allKeys.extend(theseKeys)
            if len(_key_resp_12_allKeys):
                key_resp_12.keys = _key_resp_12_allKeys[-1].name  # just the last key pressed
                key_resp_12.rt = _key_resp_12_allKeys[-1].rt
                key_resp_12.duration = _key_resp_12_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            Condition_Instruction.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Condition_Instruction.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "Condition_Instruction" ---
    for thisComponent in Condition_Instruction.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Condition_Instruction
    Condition_Instruction.tStop = globalClock.getTime(format='float')
    Condition_Instruction.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Condition_Instruction.stopped', Condition_Instruction.tStop)
    # check responses
    if key_resp_12.keys in ['', [], None]:  # No response was made
        key_resp_12.keys = None
    thisExp.addData('key_resp_12.keys',key_resp_12.keys)
    if key_resp_12.keys != None:  # we had a response
        thisExp.addData('key_resp_12.rt', key_resp_12.rt)
        thisExp.addData('key_resp_12.duration', key_resp_12.duration)
    thisExp.nextEntry()
    # the Routine "Condition_Instruction" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    p2_b2 = data.TrialHandler2(
        name='p2_b2',
        nReps=1.0, 
        method='sequential', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions(
        u'data_%s/%s_%s/%s_%s_%s' % (expInfo['condition'],expInfo['participant_1'],expInfo['participant_2'],expInfo['participant_1'],expInfo['participant_2'],"stimuli.xlsx"), 
        selection='30:40'
    )
    , 
        seed=None, 
    )
    thisExp.addLoop(p2_b2)  # add the loop to the experiment
    thisP2_b2 = p2_b2.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisP2_b2.rgb)
    if thisP2_b2 != None:
        for paramName in thisP2_b2:
            globals()[paramName] = thisP2_b2[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    for thisP2_b2 in p2_b2:
        currentLoop = p2_b2
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisP2_b2.rgb)
        if thisP2_b2 != None:
            for paramName in thisP2_b2:
                globals()[paramName] = thisP2_b2[paramName]
        
        # --- Prepare to start Routine "trial_block_p2" ---
        # create an object to store info about Routine trial_block_p2
        trial_block_p2 = data.Routine(
            name='trial_block_p2',
            components=[target_word_text_2, taboo_1_text_2, taboo_2_text_2, taboo_3_text_2, taboo_4_text_2, taboo_5_text_2, key_resp_9],
        )
        trial_block_p2.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        target_word_text_2.setText(target_word)
        taboo_1_text_2.setText(taboo_1)
        taboo_2_text_2.setText(taboo_2)
        taboo_3_text_2.setText(taboo_3)
        taboo_4_text_2.setText(taboo_4)
        taboo_5_text_2.setText(taboo_5)
        # create starting attributes for key_resp_9
        key_resp_9.keys = []
        key_resp_9.rt = []
        _key_resp_9_allKeys = []
        # Run 'Begin Routine' code from code_5
        total_trial_number = total_trial_number + 1
        recorder.set_routine_info(total_trial_number)
        mic.set_routine_info(total_trial_number)
        #mic_p2.set_routine_info(total_trial_number)
        recorder.start_recording("p2")
        recorder.clear_record_time()
        mic.start_recording_async()
        #mic_p2.start_recording_async()
        display.update_words(target_word_text_2.text, taboo_1_text_2.text, taboo_2_text_2.text, taboo_3_text_2.text, taboo_4_text_2.text, taboo_5_text_2.text)
        
        # store start times for trial_block_p2
        trial_block_p2.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        trial_block_p2.tStart = globalClock.getTime(format='float')
        trial_block_p2.status = STARTED
        thisExp.addData('trial_block_p2.started', trial_block_p2.tStart)
        trial_block_p2.maxDuration = 70
        # keep track of which components have finished
        trial_block_p2Components = trial_block_p2.components
        for thisComponent in trial_block_p2.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "trial_block_p2" ---
        # if trial has changed, end Routine now
        if isinstance(p2_b2, data.TrialHandler2) and thisP2_b2.thisN != p2_b2.thisTrial.thisN:
            continueRoutine = False
        trial_block_p2.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            # is it time to end the Routine? (based on local clock)
            if tThisFlip > trial_block_p2.maxDuration-frameTolerance:
                trial_block_p2.maxDurationReached = True
                continueRoutine = False
            
            # *target_word_text_2* updates
            
            # if target_word_text_2 is starting this frame...
            if target_word_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                target_word_text_2.frameNStart = frameN  # exact frame index
                target_word_text_2.tStart = t  # local t and not account for scr refresh
                target_word_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(target_word_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'target_word_text_2.started')
                # update status
                target_word_text_2.status = STARTED
                target_word_text_2.setAutoDraw(True)
            
            # if target_word_text_2 is active this frame...
            if target_word_text_2.status == STARTED:
                # update params
                pass
            
            # if target_word_text_2 is stopping this frame...
            if target_word_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > target_word_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    target_word_text_2.tStop = t  # not accounting for scr refresh
                    target_word_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    target_word_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'target_word_text_2.stopped')
                    # update status
                    target_word_text_2.status = FINISHED
                    target_word_text_2.setAutoDraw(False)
            
            # *taboo_1_text_2* updates
            
            # if taboo_1_text_2 is starting this frame...
            if taboo_1_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_1_text_2.frameNStart = frameN  # exact frame index
                taboo_1_text_2.tStart = t  # local t and not account for scr refresh
                taboo_1_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_1_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_1_text_2.started')
                # update status
                taboo_1_text_2.status = STARTED
                taboo_1_text_2.setAutoDraw(True)
            
            # if taboo_1_text_2 is active this frame...
            if taboo_1_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_1_text_2 is stopping this frame...
            if taboo_1_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_1_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_1_text_2.tStop = t  # not accounting for scr refresh
                    taboo_1_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_1_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_1_text_2.stopped')
                    # update status
                    taboo_1_text_2.status = FINISHED
                    taboo_1_text_2.setAutoDraw(False)
            
            # *taboo_2_text_2* updates
            
            # if taboo_2_text_2 is starting this frame...
            if taboo_2_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_2_text_2.frameNStart = frameN  # exact frame index
                taboo_2_text_2.tStart = t  # local t and not account for scr refresh
                taboo_2_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_2_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_2_text_2.started')
                # update status
                taboo_2_text_2.status = STARTED
                taboo_2_text_2.setAutoDraw(True)
            
            # if taboo_2_text_2 is active this frame...
            if taboo_2_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_2_text_2 is stopping this frame...
            if taboo_2_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_2_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_2_text_2.tStop = t  # not accounting for scr refresh
                    taboo_2_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_2_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_2_text_2.stopped')
                    # update status
                    taboo_2_text_2.status = FINISHED
                    taboo_2_text_2.setAutoDraw(False)
            
            # *taboo_3_text_2* updates
            
            # if taboo_3_text_2 is starting this frame...
            if taboo_3_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_3_text_2.frameNStart = frameN  # exact frame index
                taboo_3_text_2.tStart = t  # local t and not account for scr refresh
                taboo_3_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_3_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_3_text_2.started')
                # update status
                taboo_3_text_2.status = STARTED
                taboo_3_text_2.setAutoDraw(True)
            
            # if taboo_3_text_2 is active this frame...
            if taboo_3_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_3_text_2 is stopping this frame...
            if taboo_3_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_3_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_3_text_2.tStop = t  # not accounting for scr refresh
                    taboo_3_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_3_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_3_text_2.stopped')
                    # update status
                    taboo_3_text_2.status = FINISHED
                    taboo_3_text_2.setAutoDraw(False)
            
            # *taboo_4_text_2* updates
            
            # if taboo_4_text_2 is starting this frame...
            if taboo_4_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_4_text_2.frameNStart = frameN  # exact frame index
                taboo_4_text_2.tStart = t  # local t and not account for scr refresh
                taboo_4_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_4_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_4_text_2.started')
                # update status
                taboo_4_text_2.status = STARTED
                taboo_4_text_2.setAutoDraw(True)
            
            # if taboo_4_text_2 is active this frame...
            if taboo_4_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_4_text_2 is stopping this frame...
            if taboo_4_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_4_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_4_text_2.tStop = t  # not accounting for scr refresh
                    taboo_4_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_4_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_4_text_2.stopped')
                    # update status
                    taboo_4_text_2.status = FINISHED
                    taboo_4_text_2.setAutoDraw(False)
            
            # *taboo_5_text_2* updates
            
            # if taboo_5_text_2 is starting this frame...
            if taboo_5_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                taboo_5_text_2.frameNStart = frameN  # exact frame index
                taboo_5_text_2.tStart = t  # local t and not account for scr refresh
                taboo_5_text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(taboo_5_text_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'taboo_5_text_2.started')
                # update status
                taboo_5_text_2.status = STARTED
                taboo_5_text_2.setAutoDraw(True)
            
            # if taboo_5_text_2 is active this frame...
            if taboo_5_text_2.status == STARTED:
                # update params
                pass
            
            # if taboo_5_text_2 is stopping this frame...
            if taboo_5_text_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > taboo_5_text_2.tStartRefresh + 60-frameTolerance:
                    # keep track of stop time/frame for later
                    taboo_5_text_2.tStop = t  # not accounting for scr refresh
                    taboo_5_text_2.tStopRefresh = tThisFlipGlobal  # on global time
                    taboo_5_text_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'taboo_5_text_2.stopped')
                    # update status
                    taboo_5_text_2.status = FINISHED
                    taboo_5_text_2.setAutoDraw(False)
            
            # *key_resp_9* updates
            waitOnFlip = False
            
            # if key_resp_9 is starting this frame...
            if key_resp_9.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_9.frameNStart = frameN  # exact frame index
                key_resp_9.tStart = t  # local t and not account for scr refresh
                key_resp_9.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_9, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_9.started')
                # update status
                key_resp_9.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_9.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_9.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_9.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_9.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_9_allKeys.extend(theseKeys)
                if len(_key_resp_9_allKeys):
                    key_resp_9.keys = _key_resp_9_allKeys[-1].name  # just the last key pressed
                    key_resp_9.rt = _key_resp_9_allKeys[-1].rt
                    key_resp_9.duration = _key_resp_9_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                trial_block_p2.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in trial_block_p2.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "trial_block_p2" ---
        for thisComponent in trial_block_p2.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for trial_block_p2
        trial_block_p2.tStop = globalClock.getTime(format='float')
        trial_block_p2.tStopRefresh = tThisFlipGlobal
        thisExp.addData('trial_block_p2.stopped', trial_block_p2.tStop)
        # check responses
        if key_resp_9.keys in ['', [], None]:  # No response was made
            key_resp_9.keys = None
        p2_b2.addData('key_resp_9.keys',key_resp_9.keys)
        if key_resp_9.keys != None:  # we had a response
            p2_b2.addData('key_resp_9.rt', key_resp_9.rt)
            p2_b2.addData('key_resp_9.duration', key_resp_9.duration)
        # Run 'End Routine' code from code_5
        recorder.stop_recording()
        record_time_total = recorder.get_record_time()
        mic.stop_recording_async()
        #mic_p2.stop_recording_async()
        
        # the Routine "trial_block_p2" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "preparation" ---
        # create an object to store info about Routine preparation
        preparation = data.Routine(
            name='preparation',
            components=[Preparation_text, key_resp_6],
        )
        preparation.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # create starting attributes for key_resp_6
        key_resp_6.keys = []
        key_resp_6.rt = []
        _key_resp_6_allKeys = []
        # Run 'Begin Routine' code from code_6
        display.set_paragraph(Preparation_text.text)
        # store start times for preparation
        preparation.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        preparation.tStart = globalClock.getTime(format='float')
        preparation.status = STARTED
        thisExp.addData('preparation.started', preparation.tStart)
        preparation.maxDuration = None
        # keep track of which components have finished
        preparationComponents = preparation.components
        for thisComponent in preparation.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "preparation" ---
        # if trial has changed, end Routine now
        if isinstance(p2_b2, data.TrialHandler2) and thisP2_b2.thisN != p2_b2.thisTrial.thisN:
            continueRoutine = False
        preparation.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *Preparation_text* updates
            
            # if Preparation_text is starting this frame...
            if Preparation_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                Preparation_text.frameNStart = frameN  # exact frame index
                Preparation_text.tStart = t  # local t and not account for scr refresh
                Preparation_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Preparation_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'Preparation_text.started')
                # update status
                Preparation_text.status = STARTED
                Preparation_text.setAutoDraw(True)
            
            # if Preparation_text is active this frame...
            if Preparation_text.status == STARTED:
                # update params
                pass
            
            # *key_resp_6* updates
            waitOnFlip = False
            
            # if key_resp_6 is starting this frame...
            if key_resp_6.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_6.frameNStart = frameN  # exact frame index
                key_resp_6.tStart = t  # local t and not account for scr refresh
                key_resp_6.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_6, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_6.started')
                # update status
                key_resp_6.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_6.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_6.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_6.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_6.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_6_allKeys.extend(theseKeys)
                if len(_key_resp_6_allKeys):
                    key_resp_6.keys = _key_resp_6_allKeys[-1].name  # just the last key pressed
                    key_resp_6.rt = _key_resp_6_allKeys[-1].rt
                    key_resp_6.duration = _key_resp_6_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                preparation.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in preparation.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "preparation" ---
        for thisComponent in preparation.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for preparation
        preparation.tStop = globalClock.getTime(format='float')
        preparation.tStopRefresh = tThisFlipGlobal
        thisExp.addData('preparation.stopped', preparation.tStop)
        # check responses
        if key_resp_6.keys in ['', [], None]:  # No response was made
            key_resp_6.keys = None
        p2_b2.addData('key_resp_6.keys',key_resp_6.keys)
        if key_resp_6.keys != None:  # we had a response
            p2_b2.addData('key_resp_6.rt', key_resp_6.rt)
            p2_b2.addData('key_resp_6.duration', key_resp_6.duration)
        # the Routine "preparation" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
    # completed 1.0 repeats of 'p2_b2'
    
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    # get names of stimulus parameters
    if p2_b2.trialList in ([], [None], None):
        params = []
    else:
        params = p2_b2.trialList[0].keys()
    # save data for this loop
    p2_b2.saveAsExcel(filename + '.xlsx', sheetName='p2_b2',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])
    
    # --- Prepare to start Routine "End" ---
    # create an object to store info about Routine End
    End = data.Routine(
        name='End',
        components=[end_text, key_resp_7],
    )
    End.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_7
    key_resp_7.keys = []
    key_resp_7.rt = []
    _key_resp_7_allKeys = []
    # Run 'Begin Routine' code from code_4
    total_trial_number = total_trial_number + 1
    # store start times for End
    End.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    End.tStart = globalClock.getTime(format='float')
    End.status = STARTED
    thisExp.addData('End.started', End.tStart)
    End.maxDuration = None
    # keep track of which components have finished
    EndComponents = End.components
    for thisComponent in End.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "End" ---
    End.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *end_text* updates
        
        # if end_text is starting this frame...
        if end_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            end_text.frameNStart = frameN  # exact frame index
            end_text.tStart = t  # local t and not account for scr refresh
            end_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(end_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'end_text.started')
            # update status
            end_text.status = STARTED
            end_text.setAutoDraw(True)
        
        # if end_text is active this frame...
        if end_text.status == STARTED:
            # update params
            pass
        
        # *key_resp_7* updates
        waitOnFlip = False
        
        # if key_resp_7 is starting this frame...
        if key_resp_7.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_7.frameNStart = frameN  # exact frame index
            key_resp_7.tStart = t  # local t and not account for scr refresh
            key_resp_7.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_7, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_7.started')
            # update status
            key_resp_7.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_7.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_7.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_7.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_7.getKeys(keyList=['y','n','left','right','space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_7_allKeys.extend(theseKeys)
            if len(_key_resp_7_allKeys):
                key_resp_7.keys = _key_resp_7_allKeys[-1].name  # just the last key pressed
                key_resp_7.rt = _key_resp_7_allKeys[-1].rt
                key_resp_7.duration = _key_resp_7_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            End.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in End.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "End" ---
    for thisComponent in End.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for End
    End.tStop = globalClock.getTime(format='float')
    End.tStopRefresh = tThisFlipGlobal
    thisExp.addData('End.stopped', End.tStop)
    # check responses
    if key_resp_7.keys in ['', [], None]:  # No response was made
        key_resp_7.keys = None
    thisExp.addData('key_resp_7.keys',key_resp_7.keys)
    if key_resp_7.keys != None:  # we had a response
        thisExp.addData('key_resp_7.rt', key_resp_7.rt)
        thisExp.addData('key_resp_7.duration', key_resp_7.duration)
    # Run 'End Routine' code from code_4
    display.set_paragraph(end_text.text)
    thisExp.nextEntry()
    # the Routine "End" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    
    
    
    
    
    # Run 'End Experiment' code from code_4
    #print("Releasing resources...")
    recorder.release()
    #cv2.destroyAllWindows()
    
    # mark experiment as finished
    endExperiment(thisExp, win=win)


def saveData(thisExp):
    """
    Save data from this experiment
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    filename = thisExp.dataFileName
    # these shouldn't be strictly necessary (should auto-save)
    thisExp.saveAsPickle(filename)


def endExperiment(thisExp, win=None):
    """
    End this experiment, performing final shut down operations.
    
    This function does NOT close the window or end the Python process - use `quit` for this.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    """
    if win is not None:
        # remove autodraw from all current components
        win.clearAutoDraw()
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed
        win.flip()
    # return console logger level to WARNING
    logging.console.setLevel(logging.WARNING)
    # mark experiment handler as finished
    thisExp.status = FINISHED
    logging.flush()


def quit(thisExp, win=None, thisSession=None):
    """
    Fully quit, closing the window and ending the Python process.
    
    Parameters
    ==========
    win : psychopy.visual.Window
        Window to close.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    thisExp.abort()  # or data files will save again on exit
    # make sure everything is closed down
    if win is not None:
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed before quitting
        win.flip()
        win.close()
    logging.flush()
    if thisSession is not None:
        thisSession.stop()
    # terminate Python process
    core.quit()


# if running this experiment as a script...
if __name__ == '__main__':
    # call all functions in order
    expInfo = showExpInfoDlg(expInfo=expInfo)
    thisExp = setupData(expInfo=expInfo)
    logFile = setupLogging(filename=thisExp.dataFileName)
    win = setupWindow(expInfo=expInfo)
    setupDevices(expInfo=expInfo, thisExp=thisExp, win=win)
    run(
        expInfo=expInfo, 
        thisExp=thisExp, 
        win=win,
        globalClock='float'
    )
    saveData(thisExp=thisExp)
    quit(thisExp=thisExp, win=win)
