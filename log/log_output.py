global_log_filename = 'training_log.txt'

def setup_log_output(log_filename='training_log.txt'):
    global global_log_filename
    global_log_filename = log_filename

def log_output(*args, sep=' ', end='\n', file=None, flush=False,):
    print(*args, sep=sep, end=end, file=file, flush=flush)
    message = sep.join(map(str, args)) + end
    with open(global_log_filename, 'a', encoding='utf-8') as log_file:
        log_file.write(message)