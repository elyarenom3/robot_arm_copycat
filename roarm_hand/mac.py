"""Reads the mouse and keyboard straight from macOS, for an OpenCV window.

OpenCV's own way sleeps after every event, so it only sees about 38 mouse positions a second.
"""

import cv2
import objc
from AppKit import NSApplication, NSDefaultRunLoopMode, NSEvent, NSEventMaskAny, NSEventTypeKeyDown
from AppKit import NSEventTypeLeftMouseDown, NSEventTypeLeftMouseDragged, NSEventTypeLeftMouseUp
from Foundation import NSDate

MOUSE = {NSEventTypeLeftMouseDown: (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_FLAG_LBUTTON),
         NSEventTypeLeftMouseDragged: (cv2.EVENT_MOUSEMOVE, cv2.EVENT_FLAG_LBUTTON),
         NSEventTypeLeftMouseUp: (cv2.EVENT_LBUTTONUP, 0)}


def events(title, size, mouse, seconds):
    """Wait up to this long for something to happen, deal with all of it, and return the keys pressed.

    mouse is called like an OpenCV mouse callback. size is the width and height of the window's picture.
    """
    keys = []
    with objc.autorelease_pool():
        app = NSApplication.sharedApplication()
        NSEvent.setMouseCoalescingEnabled_(False)       # every position, not just the latest
        while True:
            event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                NSEventMaskAny, NSDate.dateWithTimeIntervalSinceNow_(seconds), NSDefaultRunLoopMode, True)
            if event is None:
                return keys
            seconds = 0
            if event.type() == NSEventTypeKeyDown:
                keys += event.characters()[:1]
                continue
            window = event.window()
            if event.type() in MOUSE and window and window.title() == title:
                view, at = window.contentView().frame().size, event.locationInWindow()
                kind, flags = MOUSE[event.type()]
                mouse(kind, at.x / view.width * size[0], (1 - at.y / view.height) * size[1], flags)
            app.sendEvent_(event)
