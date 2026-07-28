"""Secondary pygame window showing the current stimuli during the experiment.

Driven by BMC.py on a second display: shows the trial's target word (large)
above the five taboo words, or a free-text paragraph (used for instruction
screens). Runs in a daemon thread so it never blocks the PsychoPy main loop,
and shows a red warning banner when free disk space drops below 50 GB — a
session of six-camera video needs substantial space.
"""

import pygame
import threading
import time
import shutil

class WordsDisplay:
    def __init__(self):
        self.running = True
        self.screen = None
        self.words = ["1", "2", "3", "4", "5", "6"]
        self.width = 400
        self.height = 600
        self.background_color = (255, 255, 255)  # White
        self.text_color = (0, 0, 0)  # Black
        self.warning_color = (255, 0, 0)  # Red
        self.target_font_size = 48
        self.taboo_font_size = 36
        self.show_warning = False
        self.warning_message = ""
        self.paragraph = ""
        self.paragraph_font_size = 24
        
    def check_disk_space(self, min_space_gb=50):
        """Check if there's at least min_space_gb available on the current disk"""
        total, used, free = shutil.disk_usage('.')
        free_gb = free / (1024 ** 3)
        
        if free_gb < min_space_gb:
            self.show_warning = True
            self.warning_message = f"Warning: Low disk space!"
            return False
        return True
        
    def initialize_gui(self):
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Words Display")
        self.check_disk_space()
        
    def draw_words(self):
        self.screen.fill(self.background_color)
        
        # Draw warning message if needed
        if self.show_warning:
            warning_font = pygame.font.Font(None, 32)
            warning_surface = warning_font.render(self.warning_message, True, self.warning_color)
            warning_rect = warning_surface.get_rect(centerx=self.width//2, y=10)
            self.screen.blit(warning_surface, warning_rect)
            
        # Draw target word or paragraph
        if self.paragraph == "":
            target_font = pygame.font.Font(None, self.target_font_size)
            target_surface = target_font.render(self.words[0], True, self.text_color)
            target_rect = target_surface.get_rect(centerx=self.width//2, y=80 if self.show_warning else 50)
            self.screen.blit(target_surface, target_rect)
            
            # Draw taboo words
            taboo_font = pygame.font.Font(None, self.taboo_font_size)
            for i, word in enumerate(self.words[1:], 1):
                taboo_surface = taboo_font.render(word, True, self.text_color)
                taboo_rect = taboo_surface.get_rect(centerx=self.width//2, y=150 + i*70)
                self.screen.blit(taboo_surface, taboo_rect)
        else:
            # Draw paragraph at the top
            paragraph_font = pygame.font.Font(None, self.paragraph_font_size)
            words = self.paragraph.split()
            lines = []
            current_line = []
            
            # Word wrap logic
            for word in words:
                current_line.append(word)
                test_line = ' '.join(current_line)
                if paragraph_font.size(test_line)[0] > self.width - 40:
                    current_line.pop()
                    lines.append(' '.join(current_line))
                    current_line = [word]
            
            if current_line:
                lines.append(' '.join(current_line))
            
            # Draw each line starting from top
            y_position = 80 if self.show_warning else 50  # Same starting position as target word
            for line in lines:
                text_surface = paragraph_font.render(line, True, self.text_color)
                text_rect = text_surface.get_rect(centerx=self.width//2, y=y_position)
                self.screen.blit(text_surface, text_rect)
                y_position += 30  # Line spacing
        
        pygame.display.flip()
    
    def update_words(self, target_word, taboo_word1, taboo_word2, taboo_word3, taboo_word4, taboo_word5):
        self.paragraph = ""
        self.words = [target_word, taboo_word1, taboo_word2, taboo_word3, taboo_word4, taboo_word5]
    
    def start_in_thread(self):
        self.initialize_gui()
        self.display_thread = threading.Thread(target=self.run)
        self.display_thread.daemon = True
        self.display_thread.start()
    
    def close_windows(self):
        self.running = False
        pygame.quit()
    
    def run(self):
        clock = pygame.time.Clock()
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
            
            self.draw_words()
            clock.tick(1)  # 1 fps redraw is enough for a static word display
    
    def set_paragraph(self, text):
        """Set the paragraph text to be displayed at the bottom of the screen"""
        self.paragraph = text

# Example usage:
if __name__ == "__main__":
    display = WordsDisplay()
    display.start_in_thread()   
    display.set_paragraph("This is a test paragraph")
